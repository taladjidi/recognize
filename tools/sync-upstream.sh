#!/usr/bin/env bash
# Merge the upstream Recognize stable branch that supports this server's
# Nextcloud major into a new sync branch. See tools/README.md.
#
# Usage: tools/sync-upstream.sh [--dry-run]
set -euo pipefail

readonly UPSTREAM_REMOTE=upstream
readonly UPSTREAM_URL=https://github.com/nextcloud/recognize.git
readonly NC_VERSION_FILE=/usr/share/nextcloud/version.php
readonly INFO_XML=appinfo/info.xml
readonly BRANCH_PREFIX=sync/upstream-
readonly EXIT_UNRESOLVED=2

log() { printf '%s\n' "$*"; }
die() { printf 'sync-upstream: %s\n' "$*" >&2; exit 1; }

usage() {
	sed -n '2,5s/^# \{0,1\}//p' "$0"
}

nc_major() {
	[[ -r $NC_VERSION_FILE ]] || die "cannot read $NC_VERSION_FILE"
	local major
	major=$(sed -nE 's/^\$OC_Version *= *(array\(|\[) *([0-9]+).*/\2/p' "$NC_VERSION_FILE")
	[[ $major =~ ^[0-9]+$ ]] || die "no \$OC_Version in $NC_VERSION_FILE"
	printf '%s\n' "$major"
}

fetch_upstream() {
	if ! git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1; then
		log "Adding remote $UPSTREAM_REMOTE -> $UPSTREAM_URL"
		git remote add "$UPSTREAM_REMOTE" "$UPSTREAM_URL"
	fi
	git fetch --quiet --prune "$UPSTREAM_REMOTE"
}

# Prints "<min> <max>" of the <nextcloud> dependency in a ref's info.xml (max empty when open).
nc_range() {
	git show "$1:$INFO_XML" 2>/dev/null | tr '\n' ' ' \
		| grep -oE '<nextcloud[^>]*>' | head -n 1 \
		| sed -nE 's/.*min-version="([0-9]+)[^"]*".*/\1/p; s/.*max-version="([0-9]+)[^"]*".*/ \1/p' \
		| tr -d '\n'
}

# The newest upstream stable branch whose info.xml range covers the major.
pick_branch() {
	local major=$1 ref range min max
	while read -r ref; do
		range=$(nc_range "$ref")
		read -r min max <<<"$range" || true
		[[ -n ${min:-} ]] || continue
		if (( min <= major )) && { [[ -z ${max:-} ]] || (( major <= max )); }; then
			printf '%s\n' "$ref"
			return 0
		fi
	done < <(git for-each-ref --format='%(refname:short)' "refs/remotes/$UPSTREAM_REMOTE/stable*" | sort -V -r)
	die "no $UPSTREAM_REMOTE/stable* branch supports Nextcloud $major"
}

# Reads "<mode> <oid> <stage>\t<path>" lines and prints "DU\t<path>" (deleted by
# us: base and theirs, no ours) or "UU\t<path>" (any other conflict) per path.
classify_conflicts() {
	awk -F '\t' '
		{ split($1, f, " "); stages[$2] = stages[$2] f[3] }
		END {
			for (p in stages) {
				s = stages[p]
				print ((index(s, "1") && index(s, "3") && !index(s, "2")) ? "DU" : "UU") "\t" p
			}
		}' | sort -k2
}

print_conflicts() {
	local conflicts=$1 du uu
	du=$(grep -c '^DU' <<<"$conflicts" || true)
	uu=$(grep -c '^UU' <<<"$conflicts" || true)
	log "Deleted by us (kept deleted): $du"
	grep '^DU' <<<"$conflicts" | cut -f2- | sed 's/^/  /' || true
	log "Real conflicts: $uu"
	grep '^UU' <<<"$conflicts" | cut -f2- | sed 's/^/  /' || true
}

dry_run() {
	local ref=$1 out status=0
	out=$(git merge-tree --write-tree --no-messages HEAD "$ref") || status=$?
	(( status <= 1 )) || die "git merge-tree failed ($status)"
	print_conflicts "$(tail -n +2 <<<"$out" | sed '/^$/d' | classify_conflicts)"
}

require_clean_tree() {
	[[ -z $(git status --porcelain --untracked-files=no) ]] \
		|| die "working tree has uncommitted changes; commit or stash them first"
}

merge() {
	local ref=$1 branch path remaining
	require_clean_tree
	branch="$BRANCH_PREFIX${ref#"$UPSTREAM_REMOTE"/}-$(date +%Y%m%d)"
	git rev-parse --verify --quiet "refs/heads/$branch" >/dev/null && die "branch $branch already exists"
	git switch --quiet -c "$branch"
	log "Created $branch"

	git -c rerere.enabled=true -c rerere.autoUpdate=true merge --no-ff --no-commit "$ref" >/dev/null 2>&1 || true
	git rev-parse --verify --quiet MERGE_HEAD >/dev/null || die "merge of $ref did not start; see git status"

	while IFS=$'\t' read -r kind path; do
		[[ $kind == DU ]] || continue
		git rm --quiet -- "$path"
		log "kept deleted: $path"
	done < <(git ls-files -u | classify_conflicts)

	remaining=$(git diff --name-only --diff-filter=U)
	if [[ -n $remaining ]]; then
		log "Resolve these by hand, then 'git add' them and 'git commit':"
		sed 's/^/  /' <<<"$remaining"
		exit "$EXIT_UNRESOLVED"
	fi
	git commit --quiet -m "chore: merge $ref"
	log "Committed the merge of $ref on $branch"
}

main() {
	local dry=false
	case ${1:-} in
		--dry-run) dry=true ;;
		'') ;;
		-h|--help) usage; exit 0 ;;
		*) usage >&2; exit 1 ;;
	esac

	cd "$(git rev-parse --show-toplevel)"
	local major ref new
	major=$(nc_major)
	fetch_upstream
	ref=$(pick_branch "$major")
	new=$(git rev-list --count --no-merges "HEAD..$ref")
	log "Nextcloud $major -> $ref: $new new upstream commits"
	if (( new == 0 )); then
		log "Nothing to merge."
		exit 0
	fi
	if $dry; then
		dry_run "$ref"
	else
		merge "$ref"
	fi
}

main "$@"
