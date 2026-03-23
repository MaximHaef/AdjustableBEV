"""
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% Title: BEV Finetuning
% Author: Maxim
% Created: 2026-03-17
%
% Information: This is the second step for the calibration of the Birds Eye View
%              - Take and image with the checkerboard taped flush to a wall and reference the path in the main function
%              - Copy the Rotation vector and the intrinsic parameters to the "manual_calibration.py" file and move on with the next step
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""
import numpy as np
import cv2

def find_camera_rotation(intrinsic_matrix, dist_coeffs, calibration_image_path, 
                         checkerboard_size=(9, 6), square_size=0.025):
    """
    Find the rotation vector of the camera relative to a checkerboard on a wall.
    Removes yaw component to keep only pitch rotation.
    
    Parameters:
    -----------
    intrinsic_matrix : np.ndarray
        3x3 camera intrinsic matrix
    dist_coeffs : np.ndarray
        Distortion coefficients (k1, k2, p1, p2, k3)
    calibration_image_path : str
        Path to the checkerboard calibration image
    checkerboard_size : tuple
        Number of internal corners (width, height) in the checkerboard
    square_size : float
        Size of each checkerboard square in meters (or desired units)
    
    Returns:
    --------
    rvec_pitch_only : np.ndarray
        Rotation vector (3x1) with only pitch component (rotation around x-axis)
    """
    
    # Load the calibration image
    img = cv2.imread(calibration_image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Find the checkerboard corners
    ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)
    
    if not ret:
        raise ValueError("Could not find checkerboard corners in the image")
    
    # Refine corner positions for better accuracy
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    
    # Define 3D world coordinates for the checkerboard
    # The checkerboard is on the xz plane (y=0), with:
    # - x pointing right
    # - z pointing up
    # - y pointing forward (into the wall, so y=0 for all points)
    objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
    
    # Create grid of points
    for i in range(checkerboard_size[1]):  # rows (z direction - up)
        for j in range(checkerboard_size[0]):  # columns (x direction - right)
            idx = i * checkerboard_size[0] + j
            objp[idx] = [j * square_size,  # x: right
                         0,                 # y: forward (on wall, so 0)
                         -i * square_size]  # z: up (negative because checkerboard corners go down)
    
    # Solve for camera pose
    ret, rvec, tvec = cv2.solvePnP(objp, corners_refined, intrinsic_matrix, 
                                    dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    
    if not ret:
        raise ValueError("solvePnP failed to find a solution")
    
    # Convert rotation vector to rotation matrix
    R, _ = cv2.Rodrigues(rvec)
    
    print("="*50)
    print("ORIGINAL ROTATION (with yaw):")
    print("="*50)
    print("Rotation vector (rvec):")
    print(rvec.ravel())
    print("\nRotation matrix:")
    print(R)
    
    # Extract pitch angle (rotation around x-axis)
    # For rotation around x-axis, the angle can be extracted from:
    # pitch = arctan2(R[2,1], R[2,2])
    # But we need to use the correct sign convention
    pitch = np.arctan2(R[2, 1], R[2, 2])
    
    print(f"\nExtracted pitch angle: {np.degrees(pitch):.2f} degrees")
    
    # Create a pure pitch rotation matrix (rotation around x-axis only)
    # Rotation matrix for rotation around x-axis by angle pitch:
    # [1,    0,           0        ]
    # [0,  cos(pitch), -sin(pitch)]
    # [0,  sin(pitch),  cos(pitch)]
    
    R_pitch_only = np.array([[1,              0,               0],
                              [0,  np.cos(pitch), -np.sin(pitch)],
                              [0,  np.sin(pitch),  np.cos(pitch)]], dtype=np.float32)
    
    # Convert back to rotation vector
    rvec_pitch_only, _ = cv2.Rodrigues(R_pitch_only)
    
    print("\n" + "="*50)
    print("PITCH-ONLY ROTATION (yaw removed):")
    print("="*50)
    print("Rotation vector (rvec):")
    print(rvec_pitch_only.ravel())
    print("\nRotation matrix:")
    print(R_pitch_only)
    print(f"\nPitch angle: {np.degrees(pitch):.2f} degrees")
    
    print("\nTranslation vector (tvec):")
    print(tvec.ravel())
    
    # Visualize both rotations for comparison
    axis_length = square_size * 3
    axis_points = np.float32([[0, 0, 0],
                              [axis_length, 0, 0],  # x-axis (red)
                              [0, 0, -axis_length],  # z-axis (blue, pointing up)
                              [0, axis_length, 0]])  # y-axis (green, pointing forward)
    
    # Original rotation visualization
    imgpts_orig, _ = cv2.projectPoints(axis_points, rvec, tvec, intrinsic_matrix, dist_coeffs)
    imgpts_orig = imgpts_orig.astype(int)
    
    img_orig = img.copy()
    origin = tuple(imgpts_orig[0].ravel())
    img_orig = cv2.line(img_orig, origin, tuple(imgpts_orig[1].ravel()), (0, 0, 255), 3)  # x: red
    img_orig = cv2.line(img_orig, origin, tuple(imgpts_orig[2].ravel()), (255, 0, 0), 3)  # z: blue
    img_orig = cv2.line(img_orig, origin, tuple(imgpts_orig[3].ravel()), (0, 255, 0), 3)  # y: green
    cv2.putText(img_orig, "Original (with yaw)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Pitch-only rotation visualization
    imgpts_pitch, _ = cv2.projectPoints(axis_points, rvec_pitch_only, tvec, intrinsic_matrix, dist_coeffs)
    imgpts_pitch = imgpts_pitch.astype(int)
    
    img_pitch = img.copy()
    origin = tuple(imgpts_pitch[0].ravel())
    img_pitch = cv2.line(img_pitch, origin, tuple(imgpts_pitch[1].ravel()), (0, 0, 255), 3)  # x: red
    img_pitch = cv2.line(img_pitch, origin, tuple(imgpts_pitch[2].ravel()), (255, 0, 0), 3)  # z: blue
    img_pitch = cv2.line(img_pitch, origin, tuple(imgpts_pitch[3].ravel()), (0, 255, 0), 3)  # y: green
    cv2.putText(img_pitch, "Pitch only (yaw removed)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Combine images side by side
    combined = np.hstack([img_orig, img_pitch])
    cv2.imwrite('calibration_comparison.png', combined)
    
    print("\nVisualization saved to 'calibration_comparison.png'")
    print("Left: Original rotation | Right: Pitch-only rotation")
    print("Red: x-axis (right), Green: y-axis (forward), Blue: z-axis (up)")
    
    return rvec_pitch_only, tvec, R_pitch_only, pitch


# Example usage:
if __name__ == "__main__":
    # Example intrinsic parameters (replace with your actual values)
    fx, fy = 418.28, 420.39  # focal lengths in pixels
    cx, cy = 419.37, 239.30  # principal point (image center)
    
    intrinsic_matrix = np.array([[fx, 0, cx],
                                  [0, fy, cy],
                                  [0, 0, 1]], dtype=np.float32)
    
    # Distortion coefficients (set to zero if unknown)
    dist_coeffs = np.array([0.01464085, -0.03831623, 0.00032606, -0.00425115, 0.01851112], dtype=np.float64)
    
    # Path to your calibration image
    calibration_image = "checkerboard_on_wall.png"
    
    # Checkerboard parameters (adjust to match your actual checkerboard)
    checkerboard_size = (9, 6)  # (width, height) - number of internal corners
    square_size = 0.037  # Size of each square in meters
    
    try:
        rvec_pitch, tvec, R_pitch, pitch = find_camera_rotation(
            intrinsic_matrix, dist_coeffs, calibration_image, 
            checkerboard_size, square_size
        )
        
        print("\n" + "="*50)
        print("FINAL RESULTS:")
        print("="*50)
        print("Pitch-only rotation vector (use this for extrinsic parameters):")
        print(rvec_pitch.ravel())
        print(f"\nPitch angle: {np.degrees(pitch):.2f} degrees")
        
    except Exception as e:
        print(f"Error: {e}")