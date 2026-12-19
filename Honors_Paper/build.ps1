# Rebuild the short ICSCA 2027 paper from the stored run artifacts.
#
#   .\build.ps1            regenerate assets, then compile
#   .\build.ps1 -NoAssets  compile only (skip make_assets.py)
#
# Fails loudly rather than leaving a stale PDF in place.
param([switch]$NoAssets)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not $NoAssets) {
    Write-Host '== regenerating figures and tables from ../results/tables/v3 =='
    python make_assets.py
    if ($LASTEXITCODE -ne 0) { throw "make_assets.py failed ($LASTEXITCODE)" }
}

Write-Host '== latexmk =='
latexmk -pdf -interaction=nonstopmode -halt-on-error icsca2027_short.tex
if ($LASTEXITCODE -ne 0) { throw "latexmk failed ($LASTEXITCODE)" }

# The page budget is the whole point of this directory, so check it rather than
# trusting that an edit did not spill onto a ninth page.
$pages = (pdfinfo icsca2027_short.pdf | Select-String '^Pages:') -replace '\D', ''
Write-Host "== icsca2027_short.pdf: $pages pages =="
if ([int]$pages -gt 7) {
    Write-Warning "over the 6-7 page target ($pages pages) - see README.md"
}
