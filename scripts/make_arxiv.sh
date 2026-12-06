#!/bin/bash
# Build build/arxiv.zip: an arXiv upload of paper/aitnode.tex that compiles on
# its own (sections, style, .bbl and the figures it uses, in figures/), then
# check that the package compiles with pdflatex alone, as arXiv does.
#
#   bash scripts/make_arxiv.sh      (run by `make arxiv`, after `make paper`)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out=build/arxiv
rm -rf "$out" build/arxiv.zip
mkdir -p "$out/figures"

cp paper/aitnode.tex paper/neurips_2026.sty paper/aitnode.bbl "$out/"
(cd paper && find sections -name '*.tex' -exec cp --parents {} "../$out/" \;)

# figures: every \includegraphics in the sources, taken from plots/
grep -rhoP '\\includegraphics(\[[^]]*\])?\{\K[^}]+' "$out" | sort -u | while read -r fig; do
	cp "plots/$fig" "$out/figures/"
done
# arXiv re-encodes PNGs with an alpha channel (slow processing): flatten the
# copies onto white and save them as plain RGB
uv run --no-sync python - "$out"/figures/*.png <<'PY'
import sys
from PIL import Image
for path in sys.argv[1:]:
    im = Image.open(path)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.convert("RGBA").split()[-1])
        bg.save(path, optimize=True)
PY
sed -i 's|\\graphicspath{ {../plots/} }|\\graphicspath{ {figures/} }|' "$out/aitnode.tex"
grep -q '\\graphicspath{ {figures/} }' "$out/aitnode.tex" || { echo "graphicspath not rewritten" >&2; exit 1; }

# compile check in a scratch copy: two pdflatex passes, no bibtex
check=$(mktemp -d)
trap 'rm -rf "$check"' EXIT
cp -r "$out/." "$check/"
(cd "$check" && for _ in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error aitnode.tex >/dev/null; done) \
	|| { echo "package does not compile; see $check/aitnode.log" >&2; trap - EXIT; exit 1; }
if grep -qi 'undefined' "$check/aitnode.log"; then
	grep -i 'undefined' "$check/aitnode.log" >&2; echo "undefined references in the package" >&2; exit 1
fi

(cd "$out" && zip -qr ../arxiv.zip .)
echo "wrote build/arxiv.zip ($(du -h build/arxiv.zip | cut -f1)), $(grep -o 'Output written.*' "$check/aitnode.log")"
