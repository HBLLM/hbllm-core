"""
Multimodal Vision Node.

Uses a lightweight Vision Transformer to extract semantic descriptions
from images, allowing the text-based cognitive architecture to "see".
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hbllm.perception.providers.base import VisionProvider

from hbllm.network.messages import Message, MessageType
from hbllm.network.node import Node, NodeType
from hbllm.perception.vector_projector import MultimodalProjector

logger = logging.getLogger(__name__)


class VisionNode(Node):
    """
    Multimodal sensory node that converts images to dense text captions
    and extracts text via OCR, bridging visual perception to the LLM.
    """

    def __init__(
        self,
        node_id: str,
        provider: VisionProvider | None = None,
        *,
        allow_mock_provider: bool = False,
        allow_hash_embedding_fallback: bool = False,
        allowed_media_roots: tuple[str, ...] | None = None,
        ocr_timeout_s: float = 15.0,
        max_media_bytes: int = 20 * 1024 * 1024,
        max_cache_entries: int = 256,
    ) -> None:
        super().__init__(
            node_id=node_id,
            node_type=NodeType.PERCEPTION,
            capabilities=["multimodal_processing", "image_captioning", "ocr"],
        )
        self.topic_sub = "vision.process"
        self.pipeline: Any = None
        self._ocr_reader: Any = None
        self.rust_engine: Any = None
        self.change_detector: Any = None
        self.projector = MultimodalProjector(llm_dim=4096)
        self._last_caption_cache: dict[str, str] = {}
        self._last_embedding_cache: dict[str, list[float]] = {}
        self._last_embedding_kind_cache: dict[str, str] = {}
        self._vision_provider = provider  # Optional typed VisionProvider
        self._allow_mock_provider = bool(allow_mock_provider)
        self._allow_hash_embedding_fallback = bool(allow_hash_embedding_fallback)
        self._allowed_media_roots = allowed_media_roots
        self._ocr_timeout_s = max(0.1, float(ocr_timeout_s))
        self._max_media_bytes = max(1024, int(max_media_bytes))
        self._max_cache_entries = max(1, int(max_cache_entries))

    async def on_start(self) -> None:
        logger.info("Starting VisionNode. Loading ViT model...")
        import asyncio

        await asyncio.to_thread(self._load_model)
        await self.bus.subscribe(self.topic_sub, self.handle_message)
        await self.bus.subscribe("vision.ocr", self.handle_ocr)
        await self.bus.subscribe("vision.caption", self.handle_message)
        # Multi-modal workspace: participate as a competing thought source
        await self.bus.subscribe("module.evaluate", self.handle_workspace_query)
        logger.info(
            "VisionNode Ready. Subscribed to %s + vision.ocr + module.evaluate", self.topic_sub
        )

    def _load_model(self) -> None:
        # Try loading Rust engine first (fail-closed instead of silent mock in production, MM-026)
        try:
            import hbllm_perception_rs  # type: ignore

            if self._allow_mock_provider:
                self.rust_engine = hbllm_perception_rs.VisionEngine()
                self.rust_engine.load_model("mock")
                self.change_detector = hbllm_perception_rs.ChangeDetector(threshold=5)
                logger.info("Initialized Rust-native perception engine (explicit mock mode).")
                return
            logger.warning(
                "hbllm_perception_rs mock vision disabled in production (allow_mock_provider=False); "
                "continuing without mock engine."
            )
        except ImportError:
            logger.info("hbllm_perception_rs not found. Falling back to PyTorch/transformers.")
        except Exception as e:
            logger.error(
                "Failed to initialize hbllm_perception_rs: %s. Falling back to PyTorch.", e
            )

        try:
            import torch
            from transformers import pipeline  # type: ignore

            device: Any = 0 if torch.cuda.is_available() else -1
            if torch.backends.mps.is_available() and device == -1:
                # pipeline device=-1 means CPU. pipeline currently drops support for strings like 'mps' in some versions unless passed explicitly as a torch.device
                device = "mps"
            pipeline_fn: Any = pipeline
            self.pipeline = pipeline_fn(
                "image-to-text",
                model="Salesforce/blip-image-captioning-base",
                device=device,
            )
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, ConnectionError) as e:
            logger.error("Failed to load vision model: %s", e)

    async def on_stop(self) -> None:
        logger.info("Stopping VisionNode")

    async def handle_message(self, message: Message) -> Message | None:
        if message.type != MessageType.QUERY:
            return None

        image_data = message.payload.get("image_path") or message.payload.get("image_data")
        if not image_data:
            return message.create_error("No 'image_path' or 'image_data' provided in payload.")

        if not self.pipeline and not self.rust_engine:
            return message.create_error("Vision pipeline and Rust engine not initialized.")

        try:
            import asyncio

            # Scope cache strictly by tenant + principal + entity + session (MM-028)
            tenant_id = message.tenant_id or "default"
            principal_id = str(message.payload.get("principal_id") or "")
            entity_id = message.payload.get("entity_id") or "default"
            session_id = message.session_id or "default"
            cache_key = f"{tenant_id}:{principal_id}:{entity_id}:{session_id}"

            changed = True
            image_bytes = None
            if self.change_detector:
                try:
                    image_bytes = self._get_image_bytes(str(image_data))
                    changed = self.change_detector.is_changed(image_bytes)
                except (PermissionError, ValueError):
                    raise
                except Exception as e:
                    logger.error("Change detection failed: %s", e)

            if not changed and cache_key in self._last_caption_cache:
                logger.info("Frame unchanged for %s. Returning cached result.", cache_key)
                caption = self._last_caption_cache[cache_key]
                embedding = self._last_embedding_cache.get(cache_key, [])
                embedding_kind = self._last_embedding_kind_cache.get(cache_key, "unavailable")
                return message.create_response(
                    {
                        "text": caption,
                        "domain": "vision",
                        "embedding": embedding,
                        "embedding_kind": embedding_kind,
                        "cached": True,
                    }
                )

            # If changed (or first run), process image and get embedding
            caption = await asyncio.to_thread(self._process_image, str(image_data))
            embedding, embedding_kind = await asyncio.to_thread(
                self._embed_image_with_kind, str(image_data)
            )

            if len(self._last_caption_cache) >= self._max_cache_entries:
                oldest = next(iter(self._last_caption_cache))
                self._last_caption_cache.pop(oldest, None)
                self._last_embedding_cache.pop(oldest, None)
                self._last_embedding_kind_cache.pop(oldest, None)
            self._last_caption_cache[cache_key] = caption
            self._last_embedding_cache[cache_key] = embedding
            self._last_embedding_kind_cache[cache_key] = embedding_kind

            return message.create_response(
                {
                    "text": caption,
                    "domain": "vision",
                    "embedding": embedding,
                    "embedding_kind": embedding_kind,
                    "cached": False,
                }
            )
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, ConnectionError) as e:
            logger.error("Vision processing error: %s", e)
            return message.create_error(f"Vision failure: {e}")

    def _validate_media_path(self, raw_path: str) -> str:
        from pathlib import Path

        p = Path(raw_path)
        if ".." in p.parts:
            raise PermissionError(f"Path traversal rejected in media path: {raw_path!r}")
        resolved = p.resolve()
        if self._allowed_media_roots is not None:
            allowed = False
            for root in self._allowed_media_roots:
                try:
                    resolved.relative_to(Path(root).resolve())
                    allowed = True
                    break
                except ValueError:
                    continue
            if not allowed:
                raise PermissionError(f"Media path '{raw_path}' is outside allowed_media_roots")
        return str(resolved)

    def _get_image_bytes(self, path_or_hex: str) -> bytes:
        import os

        if ".." in path_or_hex and not self._is_hex_string(path_or_hex):
            raise PermissionError(f"Path traversal rejected in media path: {path_or_hex!r}")
        if os.path.exists(path_or_hex):
            safe_path = self._validate_media_path(path_or_hex)
            size = os.path.getsize(safe_path)
            if size > self._max_media_bytes:
                raise ValueError(
                    f"Media file exceeds max_media_bytes ({size} > {self._max_media_bytes})"
                )
            with open(safe_path, "rb") as f:
                return f.read()
        try:
            raw = bytes.fromhex(path_or_hex)
        except ValueError:
            safe_path = self._validate_media_path(path_or_hex)
            size = os.path.getsize(safe_path)
            if size > self._max_media_bytes:
                raise ValueError(
                    f"Media file exceeds max_media_bytes ({size} > {self._max_media_bytes})"
                )
            with open(safe_path, "rb") as f:
                return f.read()
        if len(raw) > self._max_media_bytes:
            raise ValueError(
                f"Inline image exceeds max_media_bytes ({len(raw)} > {self._max_media_bytes})"
            )
        return raw

    @staticmethod
    def _is_hex_string(s: str) -> bool:
        if not s or len(s) % 2 != 0:
            return False
        try:
            bytes.fromhex(s)
            return True
        except ValueError:
            return False

    def _process_image(self, path_or_hex: str) -> str:
        if self.rust_engine:
            try:
                image_bytes = self._get_image_bytes(path_or_hex)
                return str(self.rust_engine.caption(image_bytes))
            except Exception as e:
                logger.error("Rust captioning failed: %s. Falling back...", e)

        import os

        from hbllm.perception.safe_image import safe_open_image_bytes, safe_open_image_path

        # Handle hex encoded data or path
        try:
            if os.path.exists(path_or_hex):
                image = safe_open_image_path(path_or_hex, convert_mode="RGB")
            else:
                image = safe_open_image_bytes(bytes.fromhex(path_or_hex), convert_mode="RGB")
        except Exception:
            image = safe_open_image_path(path_or_hex, convert_mode="RGB")

        if self.pipeline:
            res = self.pipeline(image)
            return str(res[0]["generated_text"])
        raise RuntimeError("No vision model pipeline is available.")

    def _embed_image_with_kind(self, path_or_hex: str) -> tuple[list[float], str]:
        # Delegate to typed VisionProvider if available
        if self._vision_provider is not None:
            try:
                import asyncio

                image_input: Any
                if len(path_or_hex) > 512:
                    image_input = bytes.fromhex(path_or_hex)
                else:
                    import pathlib

                    image_input = pathlib.Path(path_or_hex)

                try:
                    asyncio.get_running_loop()
                    in_running_loop = True
                except RuntimeError:
                    in_running_loop = False
                if in_running_loop:
                    import concurrent.futures

                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        embedding = pool.submit(
                            asyncio.run, self._vision_provider.encode(image_input)
                        ).result()
                else:
                    embedding = asyncio.run(self._vision_provider.encode(image_input))
                return list(embedding.vector), "semantic"
            except Exception as e:
                logger.error("VisionProvider embedding failed: %s, falling back", e)

        if self.rust_engine:
            try:
                image_bytes = self._get_image_bytes(path_or_hex)
                return [float(v) for v in self.rust_engine.embed(image_bytes)], "semantic"
            except Exception as e:
                logger.error("Rust embedding extraction failed: %s", e)

        if not self._allow_hash_embedding_fallback:
            logger.debug(
                "No real vision embedding provider available; returning empty vector "
                "(allow_hash_embedding_fallback=False)."
            )
            return [], "unavailable"

        # Explicit opt-in pseudo-random deterministic hash fallback (never silent in production)
        import hashlib

        h = hashlib.sha256(path_or_hex.encode()).digest()
        emb = []
        for i in range(768):
            val = ((h[i % 32] + i) % 256) / 255.0 * 2.0 - 1.0
            emb.append(val)
        return emb, "hash_fallback"

    def _embed_image(self, path_or_hex: str) -> list[float]:
        vec, _ = self._embed_image_with_kind(path_or_hex)
        return vec

    def _extract_text_ocr_regions(self, path_or_hex: str) -> list[dict[str, Any]]:
        """Extract spatially grounded OCR regions ``{text, bbox, confidence, polygon, lang}``."""
        # Try EasyOCR first (detail=1 preserves bounding boxes & confidences)
        try:
            if self._ocr_reader is None:
                import easyocr  # type: ignore

                self._ocr_reader = easyocr.Reader(["en"], gpu=False)

            data: Any = path_or_hex
            if len(path_or_hex) > 512:
                data = bytes.fromhex(path_or_hex)

            raw_results = self._ocr_reader.readtext(data, detail=1)
            regions: list[dict[str, Any]] = []
            for item in raw_results or ():
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                quad = item[0]
                text = str(item[1]).strip()
                conf = float(item[2]) if len(item) >= 3 else 1.0
                if not text or not quad:
                    continue
                xs = [float(pt[0]) for pt in quad]
                ys = [float(pt[1]) for pt in quad]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                regions.append(
                    {
                        "text": text,
                        "bbox": [min_x, min_y, max(1.0, max_x - min_x), max(1.0, max_y - min_y)],
                        "confidence": max(0.0, min(1.0, conf)),
                        "polygon": [[float(pt[0]), float(pt[1])] for pt in quad],
                        "lang": "en",
                    }
                )
            return regions
        except ImportError:
            pass

        # Fallback: try pytesseract image_to_data for word-level bounding boxes
        try:
            import pytesseract  # type: ignore

            from hbllm.perception.safe_image import safe_open_image_bytes, safe_open_image_path

            if len(path_or_hex) > 512:
                image = safe_open_image_bytes(bytes.fromhex(path_or_hex))
            else:
                image = safe_open_image_path(path_or_hex)

            data_dict = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            texts = data_dict.get("text", [])
            lefts = data_dict.get("left", [])
            tops = data_dict.get("top", [])
            widths = data_dict.get("width", [])
            heights = data_dict.get("height", [])
            confs = data_dict.get("conf", [])
            regions = []
            for i, raw_txt in enumerate(texts):
                txt = str(raw_txt).strip()
                if not txt:
                    continue
                try:
                    raw_conf = float(confs[i])
                except (TypeError, ValueError, IndexError):
                    raw_conf = 0.0
                if raw_conf < 0:
                    continue
                lx = float(lefts[i])
                ty = float(tops[i])
                bw = max(1.0, float(widths[i]))
                bh = max(1.0, float(heights[i]))
                regions.append(
                    {
                        "text": txt,
                        "bbox": [lx, ty, bw, bh],
                        "confidence": max(0.0, min(1.0, raw_conf / 100.0)),
                        "polygon": [[lx, ty], [lx + bw, ty], [lx + bw, ty + bh], [lx, ty + bh]],
                        "lang": "en",
                    }
                )
            return regions
        except ImportError:
            pass

        logger.debug("No OCR engine available (install easyocr or pytesseract)")
        return []

    def _extract_text_ocr(self, path_or_hex: str) -> str:
        """Extract flat text from image using structured OCR regions."""
        regions = self._extract_text_ocr_regions(path_or_hex)
        return "\n".join(str(r["text"]) for r in regions) if regions else ""

    async def handle_ocr(self, message: Message) -> Message | None:
        """
        Extract text from images via OCR.

        Payload expects:
            image_path: str -> path to image file
            or
            image_data: str -> hex encoded image

        Returns:
            caption: str, ocr_text: str, combined: str

        """
        image_data = message.payload.get("image_path") or message.payload.get("image_data")
        if not image_data:
            return message.create_error("No 'image_path' or 'image_data' provided.")

        try:
            import asyncio

            data_str = str(image_data)
            # Validate path/size bounds before dispatching OCR/caption threads (MM-013 / MM-029)
            self._get_image_bytes(data_str)

            # Run caption + OCR in parallel threads with hard timeout
            caption_task = (
                asyncio.to_thread(self._process_image, data_str) if self.pipeline else None
            )
            ocr_task = asyncio.to_thread(self._extract_text_ocr_regions, data_str)

            tasks = [t for t in [caption_task, ocr_task] if t is not None]
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=self._ocr_timeout_s,
            )

            caption = ""
            ocr_regions: list[dict[str, Any]] = []

            if caption_task is not None:
                caption = str(results[0]) if not isinstance(results[0], Exception) else ""
                raw_ocr = (
                    results[1] if len(results) > 1 and not isinstance(results[1], Exception) else []
                )
                ocr_regions = raw_ocr if isinstance(raw_ocr, list) else []
            else:
                raw_ocr = results[0] if not isinstance(results[0], Exception) else []
                ocr_regions = raw_ocr if isinstance(raw_ocr, list) else []

            ocr_text = "\n".join(str(r.get("text", "")) for r in ocr_regions if r.get("text"))
            combined = caption
            if ocr_text:
                combined = f"{caption}\n\n[Extracted Text]:\n{ocr_text}" if caption else ocr_text

            return message.create_response(
                {
                    "caption": caption,
                    "ocr_text": ocr_text,
                    "ocr_regions": ocr_regions,
                    "combined": combined,
                    "domain": "vision",
                }
            )
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, ConnectionError) as e:
            logger.error("OCR processing error: %s", e)
            return message.create_error(f"OCR failure: {e}")

    async def handle_workspace_query(self, message: Message) -> Message | None:
        """
        Multi-modal workspace participation: if the query references an image,
        post a vision_perception thought (with OCR if available) to the blackboard.
        """
        payload = message.payload
        image_data = payload.get("image_path") or payload.get("image_data")

        if not image_data or (not self.pipeline and not self.rust_engine):
            return None  # Not a vision-relevant query

        try:
            import asyncio

            data_str = str(image_data)

            # Caption + OCR
            caption = await asyncio.to_thread(self._process_image, data_str)
            ocr_text = ""
            try:
                ocr_text = await asyncio.to_thread(self._extract_text_ocr, data_str)
            except (RuntimeError, ValueError, TypeError, OSError, KeyError, ConnectionError):
                pass

            raw_embedding, embedding_kind = await asyncio.to_thread(
                self._embed_image_with_kind, data_str
            )
            projected_embedding = self.projector.project_vision(raw_embedding)

            content = f"[Visual Analysis] {caption}"
            if ocr_text:
                content += f"\n[Extracted Text] {ocr_text[:500]}"

            # Post as a competing thought on the Workspace blackboard
            thought_msg = Message(
                type=MessageType.EVENT,
                source_node_id=self.node_id,
                tenant_id=message.tenant_id,
                session_id=message.session_id,
                topic="workspace.thought",
                payload={
                    "type": "vision_perception",
                    "confidence": 0.85,
                    "content": content,
                    "modality": "image",
                    "embedding": projected_embedding,
                    "embedding_kind": embedding_kind,
                },
                correlation_id=message.correlation_id,
            )
            await self.bus.publish("workspace.thought", thought_msg)
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, ConnectionError) as e:
            logger.warning("VisionNode workspace thought failed: %s", e)

        return None
