"""
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% Title: BEV Finetuning
% Author: Maxim
% Created: 2026-03-17
%
% Information: This is the final step for the calibration of the Birds eye view
%              - This script will help you finetune the extrinsic parameters by projecting dots to a calibration picture
%              - Take a calibration picture with markings on the floor in front of the car.
%              - The markings have these distances to the front axis of the car: [440.0, 1000.0, 2000.0, 3000.0] [mm]
%              - Make the projected image points align with the markers by tuning the extrinsic parameters
%              - Follow the instructions in the wiki or in the main function on the bottom 
%              - Copy the finished intrinsic and extrinsic parameters to "warper.py"
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""

import cv2
import numpy as np

def get_source_points(camera_position, camera_rotation, intrinsic_matrix, dist_coeffs, vis_dists):
    """
    This function Takes in an array of distances alongside camera parameters.
    For each element of the distance array, two points are created in world coordinates.
    These points are then projected into the image plane through the use of the camera parameters.

    The world coordinate system is defined as: 
        - x pointing right
        - y pointing forward
        - z pointing up
        !!! THIS IS A DIFFENTENT COORDINATE SYSTEM THAN THE ONE USED FOR THE PATH PLANNING/CONTROLLER !!!
    The points in the world coordinate system are chosen as: [+/- 40cm, "distance", 0]
    """
    width = 400
    source_points_real_world = []
    centerline_offset = camera_position[0][0]
    
    for vis_dist in vis_dists:
        # create points in world coordinates
        source_points_real_world.append([centerline_offset - width/2, vis_dist, 0.0])
        source_points_real_world.append([centerline_offset + width/2, vis_dist, 0.0])
    
    source_points_real_world = np.array(source_points_real_world, dtype=np.float64)
    # Reshape to (N, 1, 3) format expected by projectPoints
    source_points_real_world = source_points_real_world.reshape(-1, 1, 3)
    # Project points to image coordinate system
    src_pts_pixel, _ = cv2.projectPoints(source_points_real_world, 
                                         camera_rotation, 
                                         camera_position, 
                                         intrinsic_matrix, 
                                         dist_coeffs)
    src_pts_pixel = src_pts_pixel.reshape(-1, 2)
    return src_pts_pixel

if __name__ == "__main__":
    vis_dists = [440.0, 1000.0, 2000.0, 3000.0]    #distances of real-world markers in the calibration image.
    intrinsic_matrix = np.array([[418.27798202, 0.0, 419.36622754],  #camera intrinsic matrix
                                 [0.0, 420.39145466, 239.29590414],
                                 [0.0, 0.0, 1.0]]) 
    dist_coeffs = np.array([0.01464085, -0.03831623, 0.00032606, -0.00425115, 0.01851112], dtype=np.float64)
    
    """
    Adjust camera_rotation and camera_position to align projected markers with real-world markers:
    camera_rotation: 
            only adjust first value (pich)
    camera_position:
            measure these values and find tune if needed:
                      [horizontal shift from centerline of the car,
                      vertical distance from floor to camera,
                      horizontal distance from camera to fron axis]
    """
    path = "ground_distance_img.png" #path to calibration image
    camera_rotation = np.array([1.525, 0., 0.], dtype=np.float64)  
    camera_position = np.array([[30.0], [185], [150]], dtype=np.float64)
    
    source_points = get_source_points(camera_position=camera_position, 
                                      camera_rotation=camera_rotation, 
                                      intrinsic_matrix=intrinsic_matrix, 
                                      dist_coeffs=dist_coeffs, 
                                      vis_dists=vis_dists)
    
    img = cv2.imread(path) 
    # draw projected points onto calibration image
    for point in source_points:
        cv2.drawMarker(img, (int(point[0]), int(point[1])), (0, 0, 255), 
                      markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)
    cv2.imshow("Source Points", img)
    cv2.waitKey(0)
    cv2.imwrite('manual_calib2.png',img)