import os
import sys
import win32com.client


def export_slides(pptx_path: str, out_dir: str, slide_numbers: list[int], width: int = 1920, height: int = 1080):
    os.makedirs(out_dir, exist_ok=True)
    pptx_abs = os.path.abspath(pptx_path)
    out_abs = os.path.abspath(out_dir)

    ppt = win32com.client.Dispatch("PowerPoint.Application")
    try:
        # Open without showing window if possible; WithWindow=False avoids flashing UI
        pres = ppt.Presentations.Open(pptx_abs, ReadOnly=True, Untitled=False, WithWindow=False)
        try:
            total = pres.Slides.Count
            print(f"Opened PPTX ({total} slides): {pptx_abs}")
            for num in slide_numbers:
                if 1 <= num <= total:
                    slide = pres.Slides(num)
                    out_file = os.path.join(out_abs, f"slide_{num:02d}.png")
                    slide.Export(out_file, "PNG", width, height)
                    print(f"Exported slide {num} -> {out_file}")
                else:
                    print(f"Warning: slide {num} out of range (1..{total})")
        finally:
            pres.Close()
    finally:
        ppt.Quit()


if __name__ == "__main__":
    pptx = "./slides.pptx"
    out = "./assets/ppt"
    slides = [36, 37, 38, 39, 40, 41]
    if len(sys.argv) >= 4:
        pptx = sys.argv[1]
        out = sys.argv[2]
        slides = [int(x) for x in sys.argv[3].split(",")]
    export_slides(pptx, out, slides, width=1920, height=1080)
