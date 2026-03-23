"""
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% Title: Intrinsic Camera Calibration
% Author: Maxim
% Created: 2026-03-17
%
% Information: This is the first step for the calibration of the Birds Eye View
%              - Prepare a folder of calibration images with the checkerboard and reference the path in the main function
%              - the script calculates the intrinsic camera parameters and prints them
%              - Copy the finished intrinsic parameters to the "extrinsic_calibration.py" file and move on with the next step
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""
import cv2
import numpy as np
import glob

class CarCameraCalibration:
    def __init__(self, chessboard_size=(9, 6), square_size=0.025):
        """
        Initialize camera calibration for a top-mounted car camera.
        
        Args:
            chessboard_size: (columns, rows) of internal corners in chessboard
            square_size: Size of chessboard squares in meters (e.g., 0.025 = 25mm)
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.intrinsic_matrix = None
        self.dist_coeffs = None
        self.extrinsic_matrix = None
        self.rotation_vector = None
        self.translation_vector = None
        
    def calibrate_intrinsics(self, image_paths):
        """
        Calibrate camera intrinsic parameters using chessboard images.
        
        Args:
            image_paths: List of paths to calibration images or glob pattern
        """
        # Prepare object points (3D points in real world space)
        objp = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.chessboard_size[0], 
                               0:self.chessboard_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        # Arrays to store object points and image points
        obj_points = []  # 3D points in real world space
        img_points = []  # 2D points in image plane
        
        # Load images
        if isinstance(image_paths, str):
            images = glob.glob(image_paths)
        else:
            images = image_paths
            
        print(f"Processing {len(images)} calibration images...")
        
        for idx, fname in enumerate(images):
            img = cv2.imread(fname)
            if img is None:
                print(f"Warning: Could not read image {fname}")
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Try to improve detection with preprocessing
            # Apply adaptive histogram equalization for better contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray = clahe.apply(gray)
            
            # Find chessboard corners with multiple flags
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, flags)
            
            if ret:
                obj_points.append(objp)
                
                # Refine corner locations
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                img_points.append(corners_refined)
                
                print(f"✓ Image {idx + 1}/{len(images)}: Chessboard found")
            else:
                print(f"✗ Image {idx + 1}/{len(images)}: Chessboard not found")
        
        if len(obj_points) < 3:
            raise ValueError("Not enough valid calibration images. Need at least 3.")
        
        # Calibrate camera
        print("\nCalibrating camera intrinsics...")
        ret, self.intrinsic_matrix, self.dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, gray.shape[::-1], None, None
        )
        
        print(f"Calibration RMS error: {ret:.4f}")
        return self.intrinsic_matrix, self.dist_coeffs
    



# Example usage
if __name__ == "__main__":
    # Initialize calibrator
    # Standard chessboard is 9x6 internal corners
    calibrator = CarCameraCalibration(chessboard_size=(9, 6), square_size=0.37)
    
    # Step 1: Calibrate intrinsic parameters
    # Take 10-20 images of chessboard from different angles and distances
    print("Step 1: Calibrating intrinsic parameters...")
    path = './Infrared_calibration/*.png'
    try:
        intrinsic_matrix, dist_coeffs = calibrator.calibrate_intrinsics(
            path
        )
    except Exception as e:
        print(f"Error during intrinsic calibration: {e}")
        print("\nTo use this script:")
        print("1. Print a chessboard pattern (9x6 or modify chessboard_size)")
        print("2. Take 10-20 photos from different angles")
        print("3. Save images to './calibration_images/' folder")
        print("4. Run this script again")
        exit(1)
    
    if calibrator.intrinsic_matrix is not None:
        print("\n" + "="*60)
        print("INTRINSIC CALIBRATION RESULTS")
        print("="*60)
        print("\nIntrinsic Matrix (K):")
        print(f"\nFocal Length (fx, fy): ({calibrator.intrinsic_matrix[0,0]:.2f}, {calibrator.intrinsic_matrix[1,1]:.2f}) pixels")
        print(f"Principal Point (cx, cy): ({calibrator.intrinsic_matrix[0,2]:.2f}, {calibrator.intrinsic_matrix[1,2]:.2f}) pixels")
        print("\nDistortion Coefficients:")
        print(calibrator.dist_coeffs.ravel())
        print("="*60)
    exit(1)
