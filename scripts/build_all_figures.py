"""Rebuild the 15 figures from the distributed measurements and artwork."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from reproduce_decisions import run

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.getenv("RMFS_FIG_OUT",ROOT/"outputs/figures")).resolve()
SRC=ROOT/"figures/src"
NAMES=[f"fig{i:02d}" for i in range(1,10)]+[f"figS{i}" for i in range(1,7)]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if OUT==ROOT/"figures/pdf":
        raise ValueError("Choose a build directory distinct from the released PDF folder")
    run()
    subprocess.run([sys.executable,"-B",ROOT/"figures/scripts/plots.py"],check=True)
    with tempfile.TemporaryDirectory() as temp:
        profile=Path(temp).resolve()
        fonts=profile/"user/fonts"
        fonts.mkdir(parents=True)
        font_dir=Path(os.getenv("RMFS_FONT_DIR","/System/Library/Fonts/Supplemental"))
        for font in font_dir.glob("Arial*.ttf"):
            (fonts/font.name).symlink_to(font.resolve())
        for name in ("fig02","fig03"):
            (OUT/(name+".pdf")).unlink(missing_ok=True)
        subprocess.run(["soffice","-env:UserInstallation="+profile.as_uri(),"--headless",
                        "--convert-to","pdf","--outdir",str(OUT),
                        str(SRC/"fig02.pptx"),str(SRC/"fig03.pptx")],check=True)
    for name in NAMES:
        pdf=OUT/(name+".pdf")
        if not pdf.read_bytes().startswith(b"%PDF"):
            raise RuntimeError(name)
        subprocess.run(["pdftoppm","-png","-r","300","-singlefile",pdf,OUT/name],check=True)
        subprocess.run(["pdftoppm","-gray","-png","-r","300","-singlefile",pdf,OUT/(name+"-grey")],check=True)
    print("Built 9 main and 6 supplementary figures in",OUT)


if __name__=="__main__":
    main()
