import cv2
import numpy as np

class Warper:
    def __init__(self, width: int, height: int, ROI_width_m: float, 
                 starting_dist: float
                 ) -> None:
        dist_front_axis_ROI = 440
        self.dist_front_axis_ROI= dist_front_axis_ROI
        self.width = width
        self.height = height
        self.ROI_width_m = ROI_width_m
        self.intrinsic_matrix = np.array([[418.27798202, 0.0, 419.36622754],
                                            [0.0, 420.39145466, 239.29590414],
                                            [0.0, 0.0, 1.0]])
        self.camera_rotation = np.array([1.635, 0., 0.], dtype=np.float64)
        self.camera_position = np.array([[30.0], [185], [150]], dtype=np.float64)
        self.xoffset = 250
        
        self.transformation_matrix, self.transformation_matrix_inverse = self.transformation_from_vis_dist(starting_dist)
        
        self.vis_dist = starting_dist
    
    def get_source_points(self, vis_dist):
        centerline_offset = self.camera_position[0][0]
        src_pts_real_world = np.array([
            [ centerline_offset - self.ROI_width_m/2, self.dist_front_axis_ROI, 0],      #bottom left
            [ centerline_offset + self.ROI_width_m/2, self.dist_front_axis_ROI, 0],      #bottom right
            [ centerline_offset - self.ROI_width_m/2, vis_dist, 0],      #top left
            [ centerline_offset + self.ROI_width_m/2, vis_dist, 0]       #top right
  
        ], dtype=np.float32)
        print(src_pts_real_world)
        dist_coeffs = np.array([0.01464085, -0.03831623, 0.00032606, -0.00425115, 0.01851112], dtype=np.float64)
        src_pts_pixel, _ = cv2.projectPoints(src_pts_real_world, self.camera_rotation, self.camera_position, self.intrinsic_matrix, dist_coeffs)
        print(src_pts_pixel)
        src_pts_pixel = src_pts_pixel.reshape(-1, 2)
        return src_pts_pixel
    def transformation_from_vis_dist(self, vis_dist):
        src_pts_pixel = self.get_source_points(vis_dist)
        self.dst = np.float32(
            [
                (self.xoffset, self.height),            #bottom left
                (self.width - self.xoffset, self.height),    #bottom right
                (self.xoffset, 0),                 #top left
                (self.width - self.xoffset, 0)          #top right
            ]
        )
        self.pixel_to_meter_y = self.width-2*self.xoffset / self.ROI_width_m
        self.pixel_to_meter_x = (vis_dist - self.dist_front_axis_ROI) / self.height
        M = cv2.getPerspectiveTransform(src_pts_pixel, self.dst)
        Minv = cv2.getPerspectiveTransform(self.dst, src_pts_pixel)
        return M, Minv

    def pixel_to_real_world(self, points: np.ndarray):
        pixel_to_meter_x = self.pixel_to_meter_x
        offset_x = self.dist_front_axis_ROI
        pixel_to_meter_y = self.pixel_to_meter_y
        if points is None or len(points) == 0:
            return np.array([])
        else:
            xs_transformed = points[:,1] * pixel_to_meter_x + offset_x
            ys_transformed = -points[:,0] * pixel_to_meter_y
            real_world_points = np.vstack((xs_transformed, ys_transformed)).T
            """
            TODO: Return Points as geometrymsgs/Point[]
            """
            return real_world_points, xs_transformed, ys_transformed

    
    def set_ROI_dist(self,vis_dist):
        self.vis_dist = vis_dist
        self.transformation_matrix, self.transformation_matrix_inverse = self.transformation_from_vis_dist(vis_dist)
        

    def warp(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            return None
        return cv2.warpPerspective(image, self.transformation_matrix, (self.width, self.height), flags=(cv2.INTER_LINEAR))

    def unwarp(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            return None
        return cv2.warpPerspective(image, self.transformation_matrix_inverse, (self.width, self.height), flags=(cv2.INTER_LINEAR))

    def unwarp_vector(self, indices):
        indices = indices.reshape(-1,1,2).astype(dtype = np.float32)
        unwarped_points = cv2.perspectiveTransform(indices, self.transformation_matrix_inverse)
        return unwarped_points
    def warp_vector(self, indices):

        indices = indices.reshape(-1,1,2).astype(dtype = np.float32)
        #print(indices)
        warped_points = cv2.perspectiveTransform(indices, self.transformation_matrix)
        return warped_points
    
if __name__ == "__main__":
    warper = Warper(848, 480, 1000, 2000.0)
    source_points = warper.get_source_points(1000.0)
    img = cv2.imread("ground_distance_img.png")
    img_warped = warper.warp(img)
    cv2.imshow("Warped Image", img_warped)
    cv2.imwrite("warped_2m.png", img_warped)
    # for point in source_points:
    #     cv2.drawMarker(img, (int(point[0]), int(point[1])), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)
    # cv2.imshow("Source Points", img)
    cv2.waitKey(0)
    warper.set_ROI_dist(1000.0)
    img_warped = warper.warp(img)
    cv2.imwrite("warped_1m.png", img_warped)
    cv2.imshow("Warped Image 3000", img_warped)
    cv2.waitKey(0)