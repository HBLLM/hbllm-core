#!/bin/sh
# Run in the extracted package. Optional argument is a local baseline repository.
set -eu
export LC_ALL=C
cd "$(dirname "$0")"
sha=d4fe5dc5292df42e1a864d7ba7efe75f7a71e785
sh verify-files.sh
check_count() {
  got=$(awk 'END{print NR-1}' "audit/$1.tsv")
  [ "$got" = "$2" ] || { echo "unexpected $1 records: $got" >&2; exit 1; }
}
check_count inventory 2028
check_count test-port 3600
check_count entrypoint_matrix 211
check_count capability_contract_matrix 84
check_count state_authority_matrix 16
check_count finding_register 99
check_count new_tests 8
check_count architecture 30
check_count v4_delta 10
check_count acceptance_cases 11
check_count workspace_ports 16
check_count v3_delta 8
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
awk -F '\t' 'NR>1{print $1 " " $2}' audit/inventory.tsv | LC_ALL=C sort > "$tmp/paths"
if [ -n "${1:-}" ]; then
 git -C "$1" ls-tree -r --format='%(path) %(objectname)' "$sha" > "$tmp/native"
 LC_ALL=C sort "$tmp/native" > "$tmp/tree"
 diff -u "$tmp/paths" "$tmp/tree"
 awk -F "\t" 'NR==FNR{if(FNR>1)delta[$1]=$3;next} FNR>1{print $1 " " ($1 in delta?delta[$1]:$2)}' audit/branch_delta.tsv audit/inventory.tsv | LC_ALL=C sort > "$tmp/expected"
 git -C "$1" ls-tree -r --format='%(path) %(objectname)' ea504dbd85a30c303ef39306d6da57a099036f97 > "$tmp/current"
 LC_ALL=C sort "$tmp/current" > "$tmp/actual"
 diff -u "$tmp/expected" "$tmp/actual"
 awk 'NR==FNR{if(FNR>1)delta[$1]=$3;next} {print $1 " " ($1 in delta?delta[$1]:$2)}' audit/v3_delta.tsv "$tmp/expected" > "$tmp/v3"
 git -C "$1" ls-tree -r --format='%(path) %(objectname)' de622cea41d5bd6ba87a05d8fe132566641b636f > "$tmp/latest"
 LC_ALL=C sort "$tmp/latest" > "$tmp/current3"
 diff -u "$tmp/v3" "$tmp/current3"
 awk 'NR==FNR{if(FNR>1)delta[$1]=$3;next} {print $1 " " ($1 in delta?delta[$1]:$2)}' audit/v4_delta.tsv "$tmp/v3" > "$tmp/v4"
 git -C "$1" ls-tree -r --format='%(path) %(objectname)' 88842481e8c49f068f66d53cd32ee47e95a947ca > "$tmp/head4"
 LC_ALL=C sort "$tmp/head4" > "$tmp/current4"
 diff -u "$tmp/v4" "$tmp/current4"
fi
echo 'Baseline integrity passed. Migration completion is assessed separately.'
