#!/bin/sh
set -eu
export LC_ALL=C
root=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=${1:?Pass the path to a writable copy of audit}
(cd "$root" && sh verify-files.sh >/dev/null)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tables="inventory test-port entrypoint_matrix capability_contract_matrix state_authority_matrix finding_register branch_delta new_tests architecture discovery workspace_ports v3_delta v4_delta acceptance_cases"
case "${2:-all}" in
  all) ;;
  m1) tables=milestone ;;
  *) echo "Use migration-check.sh PROGRESS [all|m1]" >&2; exit 2 ;;
esac
for name in $tables; do
 source="$root/audit/$name.tsv"
 if [ "$name" = milestone ]; then source="$root/milestone.tsv"; fi
 awk -F '\t' -v n="$name" '
 function invalid(s){return s=="" || s~/^[[:space:]]|[[:space:]]$/ || toupper(s)~/^(OPEN|TBD|TODO|NONE|PENDING|UNKNOWN|N\/A|-|NULL|UNRESOLVED|SKIP)$/ || length(s)<3}
 function key(   i,k){k="";for(i=1;i<=NF;i++)if(i!=a&&i!=b&&i!=c)k=k FS $i;return k}
 {sub(/\r$/,"")}
 NR==FNR{
  if(FNR==1){header=$0; cols=NF;a=cols-1;b=cols;c=0
   if(n=="inventory"){a=11;b=12;c=13}
   else if(n~/_matrix$|^finding_register$/){a=cols-3;b=cols-2}
  }else expected[key()]++
  next}
 FNR==1{if($0!=header)bad++;next}
 {if(NF!=cols)bad++; found[key()]++
  if(invalid($a)||invalid($b)||$b!~/^proof\/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$/ ||
    (c && ($c!~/^(PORTED|RETAINED|RETIRED|MERGED)$/ || ($1~/\.(py|pyi|pyw)$/ && $c=="RETAINED")))) pending++
  else { if(n=="milestone" && $b!=("proof/" $1 ".txt")) bad++; print $b > list }}
 END{for(k in expected)if(found[k]!=expected[k])bad++
  for(k in found)if(!(k in expected))bad++
  print n,"mismatched:",bad+0,"unresolved:",pending+0
  if(bad||pending)exit 1}' list="$tmp/$name" "$source" "$work/$name.tsv" || fail=1
done
[ "${fail:-0}" = 0 ] || exit 1
[ ! -L "$work/proof" ] || exit 1
LC_ALL=C sort -u "$tmp"/* > "$tmp/paths"
while IFS= read -r p; do
 [ -f "$work/$p" ] && [ -s "$work/$p" ] && [ ! -L "$work/$p" ] && grep -q '[^[:space:]]' "$work/$p" || { echo "Missing or empty $p"; exit 1; }
done < "$tmp/paths"
echo "Structural checks passed. Review proofs and execute the release suite independently."
