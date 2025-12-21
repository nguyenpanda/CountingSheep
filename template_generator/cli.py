# paper_area/cli.py
from __future__ import annotations
import argparse
import cv2
import json
from pathlib import Path
import numpy as np

from selectors.manual_paper import ManualPaperSelector
from selectors.calibration import CalibrationSelector
from measurement import compute_measurement, create_mask_from_polygon, warp_mask, crop_image_by_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--output-dir", type=str, default="../template",
                help="Output directory for template and metadata (default: ./template)")
    args = ap.parse_args()

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Loop for template selection until user accepts
    template_accepted = False
    while not template_accepted:
        # Manual selection of ruler corners
        selector = ManualPaperSelector(max_w=1100, max_h=750)
        sel = selector.select(img_bgr)

        # Compute perspective-corrected image using ruler corners
        res = compute_measurement(
            img_bgr=img_bgr,
            ruler_corners=sel.ruler_corners,
        )

        # Create mask from ruler corners
        mask_original = create_mask_from_polygon(sel.ruler_corners, (img_bgr.shape[1], img_bgr.shape[0]))
        
        # Warp the mask using the same homography
        mask_warped = warp_mask(mask_original, res.H_full, res.out_size)

        # Crop the warped image to mask bounds and apply mask
        template_img, bbox = crop_image_by_mask(res.warped_bgr, mask_warped)
        
        # Display the template for preview
        print("\n=== Template Preview ===")
        print(f"Template size: {template_img.shape[1]}x{template_img.shape[0]}")
        
        cv2.namedWindow("Template Preview", cv2.WINDOW_AUTOSIZE)
        cv2.imshow("Template Preview", template_img)
        
        print("\nAccept this template?")
        print("Press 'y' to accept and proceed to calibration, 'n' to reject and retry")
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('y') or key == ord('Y'):
                template_accepted = True
                cv2.destroyAllWindows()
                break
            elif key == ord('n') or key == ord('N'):
                cv2.destroyAllWindows()
                print("Retrying template selection...\n")
                break
    
    # Now ask for calibration points on the template image
    print("\n=== Calibration ===")
    calibration_selector = CalibrationSelector(max_w=1100, max_h=750)
    cal = calibration_selector.select(template_img)
    
    # Compute mm_per_px from calibration points on the template
    mm10_endpoints = cal.mm10_endpoints
    d_px = float(np.linalg.norm(mm10_endpoints[1] - mm10_endpoints[0]))
    if d_px <= 1e-6:
        raise ValueError("Calibration points are too close.")
    mm_per_px = 10.0 / d_px
    
    # Save outputs
    image_filename = Path(args.image).stem
    
    # Save the template image (cropped and masked)
    template_path = output_dir / f"{image_filename}_template.jpg"
    cv2.imwrite(str(template_path), template_img)
    
    # Save the perspective-shifted mask
    mask_path = output_dir / f"{image_filename}_template_mask.png"
    cv2.imwrite(str(mask_path), mask_warped)
    
    # Save the metadata (pixel to mm conversion)
    metadata = {
        "image_file": str(args.image),
        "mm_per_px": float(mm_per_px),
        "template_size": [template_img.shape[1], template_img.shape[0]],
        "template_bbox": list(bbox),
        "output_size": list(res.out_size),
    }
    metadata_path = output_dir / f"{image_filename}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    # Print results
    print("\n=== Results ===")
    print(f"Scale: {mm_per_px:.6f} mm/px")
    print(f"Template size: {template_img.shape[1]}x{template_img.shape[0]}")
    print(f"Full warped size: {res.out_size}")
    print(f"\nSaved template image to: {template_path}")
    print(f"Saved template mask to: {mask_path}")
    print(f"Saved metadata to: {metadata_path}")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
