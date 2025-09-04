import numpy as np
from scipy.spatial import ConvexHull

def calculate_pose_features(keypoints, prev_positions=None, frame_time=1/30):
    """

    参数:
    keypoints: 字典，包含各部位坐标 {'nose': [x,y], 'left_ear': [x,y], ...}
    prev_positions: 上一帧的位置字典，用于计算速度 (可选)
    frame_time: 帧时间间隔，默认为1/30秒 (30fps)

    返回:
    features: 字典，包含五个特征值
    """
    # 确保所有关键点都存在
    required_keys = ['nose', 'left_ear', 'right_ear', 'tail_start', 'tail_end']
    for key in required_keys:
        if key not in keypoints:
            raise ValueError(f"缺少必要的关键点: {key}")

    # 转换为numpy数组以便计算
    points = {k: np.array(v) for k, v in keypoints.items()}

    features = {}

    # 1. Facing (朝向) - 基于耳朵和鼻子的相对位置
    def calculate_facing():
        # 计算头部中心点 (两耳中点)
        head_center = (points['left_ear'] + points['right_ear']) / 2

        # 计算从鼻子指向头部中心的向量
        nose_to_head = head_center - points['nose']

        # 计算角度 (与x轴的夹角)
        angle_rad = np.arctan2(nose_to_head[1], nose_to_head[0])
        angle_deg = np.degrees(angle_rad)

        # 标准化到0-360度
        if angle_deg < 0:
            angle_deg += 360

        return angle_deg

    # 2. Velocity (速度) - 鼻子的移动速度
    def calculate_velocity():
        if prev_positions is None or 'nose' not in prev_positions:
            return 0.0

        # 计算位移
        displacement = points['nose'] - np.array(prev_positions['nose'])

        # 计算速度 (像素/秒)
        speed = np.linalg.norm(displacement) / frame_time
        return speed

    # 3. Node Distance (关节点距离) - 计算多个关键距离
    def calculate_node_distances():
        distances = {}

        # 鼻子到左耳距离
        distances['nose_to_left_ear'] = np.linalg.norm(points['nose'] - points['left_ear'])

        # 鼻子到右耳距离
        distances['nose_to_right_ear'] = np.linalg.norm(points['nose'] - points['right_ear'])

        # 两耳之间距离
        distances['ear_to_ear'] = np.linalg.norm(points['left_ear'] - points['right_ear'])

        # 尾巴长度
        distances['tail_length'] = np.linalg.norm(points['tail_end'] - points['tail_start'])

        # 鼻子到尾巴起始点距离
        distances['nose_to_tail_start'] = np.linalg.norm(points['nose'] - points['tail_start'])

        return distances

    # 4. Skeleton Area (骨架面积) - 使用所有点计算凸包面积
    def calculate_skeleton_area():
        # 收集所有点坐标
        all_points = np.array([
            points['nose'],
            points['left_ear'],
            points['right_ear'],
            points['tail_start'],
            points['tail_end']
        ])

        # 计算凸包
        if len(all_points) >= 3:  # 凸包至少需要3个点
            hull = ConvexHull(all_points)
            return hull.volume  # 在2D中，volume就是面积
        else:
            return 0.0

    # 5. Bend Angles (弯曲角度) - 计算尾巴的弯曲角度
    def calculate_bend_angles():
        def angle_between_vectors(v1, v2):
            """计算两个向量之间的角度"""
            # 归一化向量
            v1_u = v1 / np.linalg.norm(v1)
            v2_u = v2 / np.linalg.norm(v2)

            # 计算角度（弧度）
            angle_rad = np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))

            # 转换为角度
            return np.degrees(angle_rad)

        angles = {}

        # 计算尾巴弯曲角度
        # 向量1: 尾巴起始点到鼻子
        vec1 = points['nose'] - points['tail_start']
        # 向量2: 尾巴起始点到尾巴末尾
        vec2 = points['tail_end'] - points['tail_start']

        angles['tail_bend_angle'] = angle_between_vectors(vec1, vec2)

        # 计算头部朝向角度（鼻子到耳朵连线的垂直角度）
        head_vector = points['right_ear'] - points['left_ear']
        angles['head_orientation'] = np.degrees(np.arctan2(head_vector[1], head_vector[0]))

        return angles

    # 计算所有特征
    features['facing_angle'] = calculate_facing()
    features['velocity'] = calculate_velocity()
    features['node_distances'] = calculate_node_distances()
    features['skeleton_area'] = calculate_skeleton_area()
    features['bend_angles'] = calculate_bend_angles()

    return features


# 使用示例
if __name__ == "__main__":
    # 示例坐标数据
    sample_keypoints = {
        'nose': [100, 200],
        'left_ear': [80, 180],
        'right_ear': [120, 180],
        'tail_start': [100, 250],
        'tail_end': [100, 300]
    }

    # 上一帧位置（用于速度计算）
    prev_sample_positions = {
        'nose': [95, 195]  # 假设上一帧鼻子的位置
    }

    # 计算特征
    features = calculate_pose_features(sample_keypoints, prev_sample_positions)

    # 打印结果
    print("计算得到的姿势特征:")
    print(f"朝向角度: {features['facing_angle']:.2f}°")
    print(f"移动速度: {features['velocity']:.2f} 像素/秒")
    print("\n关节点距离:")
    for name, dist in features['node_distances'].items():
        print(f"  {name}: {dist:.2f} 像素")
    print(f"\n骨架面积: {features['skeleton_area']:.2f} 平方像素")
    print("\n弯曲角度:")
    for name, angle in features['bend_angles'].items():
        print(f"  {name}: {angle:.2f}°")