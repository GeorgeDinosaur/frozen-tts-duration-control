#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: bash paper/build.sh /path/to/CVPR-2026-author-kit\n' >&2
    exit 2
fi
kit=$(cd -- "$1" && pwd)
for template in cvpr.sty ieeenat_fullname.bst; do
    if [[ ! -f "$kit/$template" ]]; then
        printf 'Missing template file: %s\n' "$kit/$template" >&2
        exit 2
    fi
done

cd -- "$(dirname -- "$0")"
export TEXINPUTS=".:$kit:${TEXINPUTS:-}"
export BSTINPUTS="$kit:.:${BSTINPUTS:-}"
main_tex="$PWD/main.tex"
pdflatex -interaction=nonstopmode -halt-on-error "$main_tex"
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error "$main_tex"
pdflatex -interaction=nonstopmode -halt-on-error "$main_tex"
