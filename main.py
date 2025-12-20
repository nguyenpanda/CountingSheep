import random
import argparse
from pathlib import Path
from nguyenpanda.swan import red, green

import sheep

def get_screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        root.destroy()
        return int(sw), int(sh)
    except Exception:
        return 1366, 768


def main():
    parser = argparse.ArgumentParser(description='Run Sheep GUI for white spread analysis')
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default='dataset',
        help='Path to the top-level dataset folder containing images'
    )
    parser.add_argument(
        '--topk', '-k',
        type=int,
        default=5,
        help='Number of top candidates to consider for ranking'
    )
    parser.add_argument(
        '--shuffle', action='store_true',
        help='Shuffle images before running the GUI'
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists() or not dataset_path.is_dir():
        print(red(f'Dataset folder "{dataset_path}" does not exist or is not a directory.'))
        return

    # Grab all image files (jpg, jpeg, png, bmp, tiff, etc.)
    IMG_ROOT = sorted(list(dataset_path.glob('**/*.jpg')) +
                      list(dataset_path.glob('**/*.jpeg')) +
                      list(dataset_path.glob('**/*.png')) +
                      list(dataset_path.glob('**/*.bmp')) +
                      list(dataset_path.glob('**/*.tiff')) +
                      list(dataset_path.glob('**/*.tif')))
    # IMG_ROOT = [Path("D:\\HCMUT\\HK251\\ComputerVision\\Spreading\\20251002\\C1\\33.jpg")]
    if not IMG_ROOT:
        print(red(f'No images found in "{dataset_path}"'))
        return

    if args.shuffle:
        random.shuffle(IMG_ROOT)
        print(green('Images shuffled.'))

    print(green('Launching Sheep GUI App...'))
    gui = sheep.gui.GUI(IMG_ROOT, topk=args.topk)
    try:
        gui.run()
    except Exception as e:
        print(red(e))


if __name__ == '__main__':
    main()
