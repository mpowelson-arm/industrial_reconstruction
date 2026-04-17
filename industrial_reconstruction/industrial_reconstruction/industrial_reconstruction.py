# Copyright 2022 Southwest Research Institute
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros.buffer import Buffer
from tf2_ros import TransformListener
import open3d as o3d
import numpy as np

from pyquaternion import Quaternion
from collections import deque
from os.path import exists, join, isfile
from sensor_msgs.msg import Image, CameraInfo
from message_filters import ApproximateTimeSynchronizer, Subscriber
from src.industrial_reconstruction.utility.file import make_clean_folder, write_pose, read_pose, save_intrinsic_as_json, make_folder_keep_contents
from industrial_reconstruction_msgs.srv import StartReconstruction, StopReconstruction
from src.industrial_reconstruction.utility.ros import getIntrinsicsFromMsg, meshToRos, transformStampedToVectors

# ROS Image message -> OpenCV2 image converter
from cv_bridge import CvBridge, CvBridgeError
# OpenCV2 for saving an image
from visualization_msgs.msg import Marker

def filterNormals(mesh, direction, angle):
   mesh.compute_vertex_normals()
   tri_normals = np.asarray(mesh.triangle_normals)
   dot_prods = tri_normals @ direction
   mesh.remove_triangles_by_mask(dot_prods < np.cos(angle))
   return mesh


def _stamp_delta_seconds(lhs, rhs):
    return (lhs.sec + lhs.nanosec * 1e-9) - (rhs.sec + rhs.nanosec * 1e-9)


def _clock_delta_seconds(lhs, rhs):
    return (lhs.nanoseconds - rhs.nanoseconds) * 1e-9


def _mesh_stats(mesh):
    return len(mesh.vertices), len(mesh.triangles)


# Temporary local-fork experiment:
# use Open3D RGB-D odometry to refine poses offline before TSDF integration.
# Keep this disabled by default for the demo path to avoid extra post-scan CPU load.
HARDCODED_POSE_REFINEMENT_ENABLED = False
HARDCODED_POSE_REFINEMENT_MIN_DEPTH = 0.1
HARDCODED_POSE_REFINEMENT_MAX_DEPTH_DIFF = 0.07
HARDCODED_POSE_REFINEMENT_MAX_TRANSLATION_CORRECTION_M = 0.20
HARDCODED_POSE_REFINEMENT_MAX_ROTATION_CORRECTION_RAD = np.radians(20.0)


def _rotation_angle_from_matrix(rotation):
    trace_term = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(trace_term)

class IndustrialReconstruction(Node):

    def __init__(self):
        super().__init__('industrial_reconstruction')

        self.bridge = CvBridge()

        self.buffer = Buffer()
        self.tf_listener = TransformListener(buffer=self.buffer, node=self)

        self.tsdf_volume = None
        self.intrinsics = None
        self.crop_box = None
        self.crop_mesh = False
        self.crop_box_msg = Marker()
        self.tracking_frame = ''
        self.relative_frame = ''
        self.translation_distance = 0.05  # 5cm
        self.rotational_distance = 0.01  # Quaternion Distance

        ####################################################################
        # See Open3d function create_from_color_and_depth for more details #
        ####################################################################
        # The ratio to scale depth values. The depth values will first be scaled and then truncated.
        self.depth_scale = 1000.0
        # Depth values larger than depth_trunc gets truncated to 0. The depth values will first be scaled and then truncated.
        self.depth_trunc = 3.0
        # Whether to convert RGB image to intensity image.
        self.convert_rgb_to_intensity = False

        # Used to store the data used for constructing TSDF
        self.sensor_data = deque()
        self.color_images = []
        self.depth_images = []
        self.rgb_poses = []
        self.prev_pose_rot = np.array([1.0, 0.0, 0.0, 0.0])
        self.prev_pose_tran = np.array([0.0, 0.0, 0.0])

        self.tsdf_integration_data = deque()
        self.integration_done = True
        self.live_integration = False
        self.mesh_pub = None
        self.tsdf_volume_pub = None

        self.record = False
        self.frame_count = 0
        self.processed_frame_count = 0
        self.reconstructed_frame_count = 0

        self.declare_parameter("depth_image_topic", "")
        self.declare_parameter("color_image_topic", "")
        self.declare_parameter("camera_info_topic", "")
        self.declare_parameter("cache_count", 10)
        self.declare_parameter("slop", 0.01)
        self.declare_parameter("tf_lookup_timeout_sec", 0.1)
        self.declare_parameter("processing_delay_sec", 1.0)
        self.declare_parameter("max_tf_wait_sec", 2.0)
        self.declare_parameter("drain_retry_period_sec", 0.05)

        try:
            self.depth_image_topic = str(self.get_parameter('depth_image_topic').value)
        except:
            self.get_logger().error("Failed to load depth_image_topic parameter")
        try:
            self.color_image_topic = str(self.get_parameter('color_image_topic').value)
        except:
            self.get_logger().error("Failed to load color_image_topic parameter")
        try:
            self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        except:
            self.get_logger().error("Failed to load camera_info_topic parameter")
        try:
            self.cache_count = int(self.get_parameter('cache_count').value)
        except:
            self.get_logger().info("Failed to load cache_count parameter")
        try:
            self.slop = float(self.get_parameter('slop').value)
        except:
            self.get_logger().info("Failed to load slop parameter")
        try:
            self.tf_lookup_timeout_sec = float(self.get_parameter('tf_lookup_timeout_sec').value)
        except:
            self.tf_lookup_timeout_sec = 0.1
            self.get_logger().info("Failed to load tf_lookup_timeout_sec parameter")
        try:
            self.processing_delay_sec = float(self.get_parameter('processing_delay_sec').value)
        except:
            self.processing_delay_sec = 1.0
            self.get_logger().info("Failed to load processing_delay_sec parameter")
        try:
            self.max_tf_wait_sec = float(self.get_parameter('max_tf_wait_sec').value)
        except:
            self.max_tf_wait_sec = 2.0
            self.get_logger().info("Failed to load max_tf_wait_sec parameter")
        try:
            self.drain_retry_period_sec = float(self.get_parameter('drain_retry_period_sec').value)
        except:
            self.drain_retry_period_sec = 0.05
            self.get_logger().info("Failed to load drain_retry_period_sec parameter")
        allow_headerless = False

        self.get_logger().info("depth_image_topic - " + self.depth_image_topic)
        self.get_logger().info("color_image_topic - " + self.color_image_topic)
        self.get_logger().info("camera_info_topic - " + self.camera_info_topic)

        self.depth_sub = Subscriber(self, Image, self.depth_image_topic)
        self.color_sub = Subscriber(self, Image, self.color_image_topic)
        self.tss = ApproximateTimeSynchronizer([self.depth_sub, self.color_sub], self.cache_count, self.slop,
                                               allow_headerless)
        self.tss.registerCallback(self.cameraCallback)

        self.info_sub = self.create_subscription(CameraInfo, self.camera_info_topic, self.cameraInfoCallback, 10)

        publisher_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.mesh_pub = self.create_publisher(Marker, "industrial_reconstruction_mesh", publisher_qos)
        self.tsdf_volume_pub = self.create_publisher(Marker, "tsdf_volume", publisher_qos)

        self.start_server = self.create_service(StartReconstruction, 'start_reconstruction',
                                                self.startReconstructionCallback)
        self.stop_server = self.create_service(StopReconstruction, 'stop_reconstruction',
                                               self.stopReconstructionCallback)


    def archiveData(self, path_output):
        path_depth = join(path_output, "depth")
        path_color = join(path_output, "color")
        path_pose = join(path_output, "pose")

        make_folder_keep_contents(path_output)
        make_clean_folder(path_depth)
        make_clean_folder(path_color)
        make_clean_folder(path_pose)

        for s in range(len(self.color_images)):
            # Save your OpenCV2 image as a jpeg
            o3d.io.write_image("%s/%06d.png" % (path_depth, s), self.depth_images[s])
            o3d.io.write_image("%s/%06d.jpg" % (path_color, s), self.color_images[s])
            write_pose("%s/%06d.pose" % (path_pose, s), self.rgb_poses[s])
            save_intrinsic_as_json(join(path_output, "camera_intrinsic.json"), self.intrinsics)


    def startReconstructionCallback(self, req, res):
        self.get_logger().info(" Start Reconstruction")

        self.color_images.clear()
        self.depth_images.clear()
        self.rgb_poses.clear()
        self.sensor_data.clear()
        self.tsdf_integration_data.clear()
        self.prev_pose_rot = np.array([1.0, 0.0, 0.0, 0.0])
        self.prev_pose_tran = np.array([0.0, 0.0, 0.0])

        if (np.isclose(req.tsdf_params.min_box_values.x, req.tsdf_params.max_box_values.x) and
                np.isclose(req.tsdf_params.min_box_values.y, req.tsdf_params.max_box_values.y) and
                np.isclose(req.tsdf_params.min_box_values.z, req.tsdf_params.max_box_values.z)):
            self.crop_mesh = False
        else:
            self.crop_mesh = True
            min_bound = np.asarray(
                [req.tsdf_params.min_box_values.x, req.tsdf_params.min_box_values.y, req.tsdf_params.min_box_values.z])
            max_bound = np.asarray(
                [req.tsdf_params.max_box_values.x, req.tsdf_params.max_box_values.y, req.tsdf_params.max_box_values.z])
            self.crop_box = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)

            self.crop_box_msg.type = self.crop_box_msg.CUBE
            self.crop_box_msg.action = self.crop_box_msg.ADD
            self.crop_box_msg.id = 1
            self.crop_box_msg.frame_locked = True
            self.crop_box_msg.scale.x = max_bound[0] - min_bound[0]
            self.crop_box_msg.scale.y = max_bound[1] - min_bound[1]
            self.crop_box_msg.scale.z = max_bound[2] - min_bound[2]
            self.crop_box_msg.pose.position.x = (min_bound[0] + max_bound[0]) / 2.0
            self.crop_box_msg.pose.position.y = (min_bound[1] + max_bound[1]) / 2.0
            self.crop_box_msg.pose.position.z = (min_bound[2] + max_bound[2]) / 2.0
            self.crop_box_msg.pose.orientation.w = 1.0
            self.crop_box_msg.pose.orientation.x = 0.0
            self.crop_box_msg.pose.orientation.y = 0.0
            self.crop_box_msg.pose.orientation.z = 0.0
            self.crop_box_msg.color.r = 1.0
            self.crop_box_msg.color.g = 0.0
            self.crop_box_msg.color.b = 0.0
            self.crop_box_msg.color.a = 0.25
            self.crop_box_msg.header.frame_id = req.relative_frame

            self.tsdf_volume_pub.publish(self.crop_box_msg)

        self.frame_count = 0
        self.processed_frame_count = 0
        self.reconstructed_frame_count = 0

        self.tsdf_volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=req.tsdf_params.voxel_length,
            sdf_trunc=req.tsdf_params.sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

        self.depth_scale = req.rgbd_params.depth_scale
        self.depth_trunc = req.rgbd_params.depth_trunc
        self.convert_rgb_to_intensity = req.rgbd_params.convert_rgb_to_intensity
        self.tracking_frame = req.tracking_frame
        self.relative_frame = req.relative_frame
        self.translation_distance = req.translation_distance
        self.rotational_distance = req.rotational_distance

        self.live_integration = req.live
        self.record = True

        res.success = True
        return res

    def stopReconstructionCallback(self, req, res):
        self.get_logger().info("Stop Reconstruction")
        if not self.record:
            res.success = False
            res.message = "Start reconstruction hasn't been called yet"
            self.get_logger().error(res.message)
            return res

        self.record = False

        while not self.integration_done:
            self.create_rate(1).sleep()

        drain_deadline = self.get_clock().now() + Duration(seconds=self.max_tf_wait_sec)
        while len(self.sensor_data) > 0:
            queue_size_before = len(self.sensor_data)
            self.processPendingFrames(final_drain=True)
            if len(self.sensor_data) == 0:
                break
            if len(self.sensor_data) < queue_size_before:
                continue
            if self.get_clock().now() >= drain_deadline:
                self.get_logger().warning(
                    "Dropping %d queued frame(s) because TF was still unavailable after %.3f seconds"
                    % (len(self.sensor_data), self.max_tf_wait_sec)
                )
                self.sensor_data.clear()
                break
            time.sleep(self.drain_retry_period_sec)

        self.get_logger().info("Generating mesh")
        self.get_logger().info(
            "Reconstruction summary: processed_frames=%d cached_tsdf_frames=%d queued_sensor_frames=%d" % (
                self.processed_frame_count, len(self.tsdf_integration_data), len(self.sensor_data)
            )
        )
        if not self.live_integration:
            integration_frames = self.getIntegrationFrames()
            for data in integration_frames:
                try:
                    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                        data[1], data[0], self.depth_scale, self.depth_trunc, False)
                    self.tsdf_volume.integrate(rgbd, self.intrinsics, np.linalg.inv(data[2]))
                except Exception as e:
                    res.success = False
                    res.message = "Failed to integrate cached frame into TSDF: " + str(e)
                    self.get_logger().error(res.message)
                    return res

        point_cloud = self.tsdf_volume.extract_point_cloud()
        if len(point_cloud.points) == 0:
          res.success = False
          res.message = "The TSDF is empty"
          self.get_logger().error(res.message)
          return res

        mesh = self.tsdf_volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        mesh_vertices, mesh_triangles = _mesh_stats(mesh)
        self.get_logger().info(
            "Mesh before crop/filter: vertices=%d triangles=%d" % (mesh_vertices, mesh_triangles)
        )

        if self.crop_mesh:
            cropped_mesh = mesh.crop(self.crop_box)
            cropped_vertices, cropped_triangles = _mesh_stats(cropped_mesh)
            self.get_logger().info(
                "Mesh after crop: vertices=%d triangles=%d" % (cropped_vertices, cropped_triangles)
            )
        else:
            cropped_mesh = mesh
            self.get_logger().info("Mesh crop disabled")

        # Mesh filtering
        for norm_filt in req.normal_filters:
            dir = np.array([norm_filt.normal_direction.x, norm_filt.normal_direction.y, norm_filt.normal_direction.z]).reshape(3,1)
            cropped_mesh = filterNormals(cropped_mesh, dir, np.radians(norm_filt.angle))
            filt_vertices, filt_triangles = _mesh_stats(cropped_mesh)
            self.get_logger().info(
                "Mesh after normal filter angle=%.3f dir=(%.3f, %.3f, %.3f): vertices=%d triangles=%d" % (
                    norm_filt.angle,
                    norm_filt.normal_direction.x,
                    norm_filt.normal_direction.y,
                    norm_filt.normal_direction.z,
                    filt_vertices,
                    filt_triangles,
                )
            )

        triangle_clusters, cluster_n_triangles, cluster_area = (cropped_mesh.cluster_connected_triangles())
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        cluster_area = np.asarray(cluster_area)
        triangles_to_remove = cluster_n_triangles[triangle_clusters] < req.min_num_faces
        cropped_mesh.remove_triangles_by_mask(triangles_to_remove)
        cropped_mesh.remove_unreferenced_vertices()
        final_vertices, final_triangles = _mesh_stats(cropped_mesh)
        self.get_logger().info(
            "Mesh after min_faces=%d filtering: vertices=%d triangles=%d" % (
                req.min_num_faces, final_vertices, final_triangles
            )
        )

        if len(cropped_mesh.vertices) == 0 or len(cropped_mesh.triangles) == 0:
            res.success = False
            res.message = "The reconstructed mesh is empty after cropping/filtering"
            self.get_logger().error(res.message)
            return res


        o3d.io.write_triangle_mesh(req.mesh_filepath, cropped_mesh, False, True)
        mesh_msg = meshToRos(cropped_mesh)
        mesh_msg.header.frame_id = self.relative_frame
        self.mesh_pub.publish(mesh_msg)
        self.get_logger().info("Mesh Saved to " + req.mesh_filepath)

        if (req.archive_directory != ""):
            self.get_logger().info("Archiving data to " + req.archive_directory)
            self.archiveData(req.archive_directory)
            archive_mesh_filepath = join(req.archive_directory, "integrated.ply")
            o3d.io.write_triangle_mesh(archive_mesh_filepath, mesh, False, True)

        self.get_logger().info("DONE")
        res.success = True
        res.message = "Mesh Saved to " + req.mesh_filepath
        return res

    def createRgbdImage(self, depth_image, color_image):
        return o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_image,
            depth_image,
            self.depth_scale,
            self.depth_trunc,
            False,
        )

    def poseRefinementIsReasonable(self, tf_pose, refined_pose):
        correction = np.linalg.inv(tf_pose) @ refined_pose
        translation_correction = np.linalg.norm(correction[:3, 3])
        rotation_correction = _rotation_angle_from_matrix(correction[:3, :3])
        return (
            translation_correction <= HARDCODED_POSE_REFINEMENT_MAX_TRANSLATION_CORRECTION_M
            and rotation_correction <= HARDCODED_POSE_REFINEMENT_MAX_ROTATION_CORRECTION_RAD
        )

    def getIntegrationFrames(self):
        frames = list(self.tsdf_integration_data)
        self.tsdf_integration_data.clear()

        if (
            self.live_integration
            or not HARDCODED_POSE_REFINEMENT_ENABLED
            or len(frames) < 2
            or self.intrinsics is None
        ):
            return frames

        self.get_logger().info(
            "Running hardcoded RGB-D odometry pose refinement on %d frame(s)" % len(frames)
        )

        option = o3d.pipelines.odometry.OdometryOption()
        option.min_depth = HARDCODED_POSE_REFINEMENT_MIN_DEPTH
        option.max_depth = self.depth_trunc
        option.max_depth_diff = HARDCODED_POSE_REFINEMENT_MAX_DEPTH_DIFF
        jacobian = o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()

        refined_frames = [[frames[0][0], frames[0][1], frames[0][2]]]
        refined_poses = [frames[0][2]]
        previous_rgbd = self.createRgbdImage(frames[0][0], frames[0][1])

        successful_updates = 0
        rejected_updates = 0
        failed_updates = 0

        for idx in range(1, len(frames)):
            frame = frames[idx]
            current_rgbd = self.createRgbdImage(frame[0], frame[1])
            tf_prev_pose = frames[idx - 1][2]
            tf_curr_pose = frame[2]
            initial_guess = np.linalg.inv(tf_curr_pose) @ tf_prev_pose

            try:
                success, refined_relative_transform, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
                    previous_rgbd,
                    current_rgbd,
                    self.intrinsics,
                    initial_guess,
                    jacobian,
                    option,
                )
            except Exception as exc:
                success = False
                failed_updates += 1
                self.get_logger().warning(
                    "Pose refinement threw for frame %d, falling back to TF pose: %s" % (idx, str(exc))
                )

            refined_pose = tf_curr_pose
            if success:
                candidate_pose = refined_poses[-1] @ np.linalg.inv(refined_relative_transform)
                if self.poseRefinementIsReasonable(tf_curr_pose, candidate_pose):
                    refined_pose = candidate_pose
                    successful_updates += 1
                else:
                    rejected_updates += 1
                    self.get_logger().warning(
                        "Rejected refined pose for frame %d because it diverged too far from TF" % idx
                    )
            else:
                failed_updates += 1
                self.get_logger().warning(
                    "Pose refinement failed for frame %d, falling back to TF pose" % idx
                )

            refined_poses.append(refined_pose)
            refined_frames.append([frame[0], frame[1], refined_pose])
            previous_rgbd = current_rgbd

        if len(self.rgb_poses) == len(refined_poses):
            self.rgb_poses = refined_poses

        self.get_logger().info(
            "Pose refinement summary: refined=%d rejected=%d failed=%d tf_fallbacks=%d" % (
                successful_updates,
                rejected_updates,
                failed_updates,
                rejected_updates + failed_updates,
            )
        )
        return refined_frames

    def processPendingFrames(self, final_drain=False):
        if self.frame_count <= 30:
            return

        while len(self.sensor_data) > 0:
            data = self.sensor_data[0]
            frame_time = Time.from_msg(data[2])
            age_sec = _clock_delta_seconds(self.get_clock().now(), frame_time)

            if not final_drain and age_sec < self.processing_delay_sec:
                return

            if self.buffer.can_transform(
                self.relative_frame,
                self.tracking_frame,
                data[2],
                timeout=Duration(seconds=0.0),
            ):
                try:
                    gm_tf_stamped = self.buffer.lookup_transform(
                        self.relative_frame,
                        self.tracking_frame,
                        data[2],
                        timeout=Duration(seconds=self.tf_lookup_timeout_sec),
                    )
                except Exception as e:
                    if age_sec >= self.max_tf_wait_sec:
                        self.get_logger().error(
                            "Dropping frame after TF lookup failure %.3f s after image stamp: %s"
                            % (age_sec, str(e))
                        )
                        self.sensor_data.popleft()
                    return

                self.sensor_data.popleft()
                self.processFrameWithTransform(data, gm_tf_stamped)
                continue

            if age_sec >= self.max_tf_wait_sec:
                self.get_logger().error(
                    "Dropping frame because TF was unavailable %.3f s after image stamp"
                    % age_sec
                )
                self.sensor_data.popleft()
                continue

            return

    def processFrameWithTransform(self, data, gm_tf_stamped):
        rgb_t, rgb_r = transformStampedToVectors(gm_tf_stamped)
        rgb_r_quat = Quaternion(rgb_r)

        tran_dist = np.linalg.norm(rgb_t - self.prev_pose_tran)
        rot_dist = Quaternion.absolute_distance(Quaternion(self.prev_pose_rot), rgb_r_quat)

        # TODO: Testing if this is a good practice, min jump to accept data
        if (tran_dist < self.translation_distance) and (rot_dist < self.rotational_distance):
            return

        self.prev_pose_tran = rgb_t
        self.prev_pose_rot = rgb_r
        rgb_pose = rgb_r_quat.transformation_matrix
        rgb_pose[0, 3] = rgb_t[0]
        rgb_pose[1, 3] = rgb_t[1]
        rgb_pose[2, 3] = rgb_t[2]

        self.depth_images.append(data[0])
        self.color_images.append(data[1])
        self.rgb_poses.append(rgb_pose)
        if self.live_integration and self.tsdf_volume is not None:
            self.integration_done = False
            try:
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    data[1], data[0], self.depth_scale, self.depth_trunc, False)
                self.tsdf_volume.integrate(rgbd, self.intrinsics, np.linalg.inv(rgb_pose))
                self.processed_frame_count += 1
                if self.processed_frame_count % 50 == 0:
                    mesh = self.tsdf_volume.extract_triangle_mesh()
                    if self.crop_mesh:
                        cropped_mesh = mesh.crop(self.crop_box)
                    else:
                        cropped_mesh = mesh
                    if len(cropped_mesh.vertices) > 0 and len(cropped_mesh.triangles) > 0:
                        mesh_msg = meshToRos(cropped_mesh)
                        mesh_msg.header.stamp = self.get_clock().now().to_msg()
                        mesh_msg.header.frame_id = self.relative_frame
                        self.mesh_pub.publish(mesh_msg)
            except Exception as e:
                self.get_logger().error("Error processing images into tsdf: " + str(e))
            finally:
                self.integration_done = True
        else:
            self.tsdf_integration_data.append([data[0], data[1], rgb_pose])
            self.processed_frame_count += 1

    def cameraCallback(self, depth_image_msg, rgb_image_msg):
        if self.record:
            try:
                # Convert your ROS Image message to OpenCV2
                # TODO: Generalize image type
                cv2_depth_img = self.bridge.imgmsg_to_cv2(depth_image_msg, "16UC1")
                cv2_rgb_img = self.bridge.imgmsg_to_cv2(rgb_image_msg, rgb_image_msg.encoding)
            except CvBridgeError:
                self.get_logger().error("Error converting ros msg to cv img")
                return
            else:
                self.sensor_data.append(
                    [o3d.geometry.Image(cv2_depth_img), o3d.geometry.Image(cv2_rgb_img), rgb_image_msg.header.stamp])
                self.frame_count += 1
                self.processPendingFrames()

    def cameraInfoCallback(self, camera_info):
        self.intrinsics = getIntrinsicsFromMsg(camera_info)


def main(args=None):
    rclpy.init(args=args)
    industrial_reconstruction = IndustrialReconstruction()
    rclpy.spin(industrial_reconstruction)
    industrial_reconstruction.destroy_node()
    rclpy.shutdown()
