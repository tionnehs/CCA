import pandas as pd
import numpy as np
import os


def is_valid_row(row):
    """
    检查该行数据是否有效
    只允许尾巴末端缺失，其他部位必须存在
    """
    # 检查鼻子数据
    if pd.isna(row['nose1.score']) or pd.isna(row['nose1.x']) or pd.isna(row['nose1.y']):
        return False

    # 检查左耳数据
    if pd.isna(row['earL1.score']) or pd.isna(row['earL1.x']) or pd.isna(row['earL1.y']):
        return False

    # 检查右耳数据
    if pd.isna(row['earR1.score']) or pd.isna(row['earR1.x']) or pd.isna(row['earR1.y']):
        return False

    # 检查尾巴根部数据
    if pd.isna(row['tailstart1.score']) or pd.isna(row['tailstart1.x']) or pd.isna(row['tailstart1.y']):
        return False

    # 尾巴末端允许缺失
    return True


def filter_concurrent_tracks(csv_file_path, output_suffix="_washed"):
    """
    过滤掉没有同时存在track0和track1的帧，并过滤掉除尾巴末端外其他部位缺失的数据

    参数:
    csv_file_path: 输入CSV文件路径
    output_suffix: 输出文件后缀（默认"_washed"）

    返回:
    清洗后的DataFrame和输出文件路径
    """
    # 生成输出文件路径
    file_dir = os.path.dirname(csv_file_path)
    file_name = os.path.basename(csv_file_path)
    name_without_ext, ext = os.path.splitext(file_name)
    output_file_path = os.path.join(file_dir, f"{name_without_ext}{output_suffix}{ext}")

    # 读取CSV文件
    df = pd.read_csv(csv_file_path)

    print(f"原始数据文件: {csv_file_path}")
    print(f"输出文件: {output_file_path}")
    print(f"原始数据总行数: {len(df)}")

    # 第一步：找出同时存在track0和track1的帧
    frames_with_both_tracks = []
    grouped = df.groupby('frame_idx')

    for frame, group in grouped:
        tracks_in_frame = group['track'].unique()
        if 'track_0' in tracks_in_frame and 'track_1' in tracks_in_frame:
            frames_with_both_tracks.append(frame)

    print(f"同时存在track0和track1的帧数: {len(frames_with_both_tracks)}")

    if len(frames_with_both_tracks) == 0:
        print("警告: 没有找到同时存在track0和track1的帧！")
        return df, output_file_path

    # 过滤数据，只保留同时有track0和track1的帧
    concurrent_df = df[df['frame_idx'].isin(frames_with_both_tracks)].copy()
    print(f"第一步过滤后数据行数: {len(concurrent_df)}")

    # 第二步：过滤掉除尾巴末端外其他部位缺失的数据
    filtered_df = concurrent_df[concurrent_df.apply(is_valid_row, axis=1)].copy()

    print(f"第二步过滤后数据行数: {len(filtered_df)}")
    print(f"总过滤掉行数: {len(concurrent_df) - len(filtered_df)}")

    # 验证清洗结果
    print("\n最终各track的帧数统计:")
    filtered_track_counts = filtered_df['track'].value_counts()
    for track, count in filtered_track_counts.items():
        print(f"  {track}: {count} 帧")

    # 检查是否每帧都有两个track
    filtered_grouped = filtered_df.groupby('frame_idx')
    consistent_frames = 0

    for frame, group in filtered_grouped:
        if len(group) == 2:  # 每帧应该有2行数据（track0和track1）
            consistent_frames += 1

    print(f"有效帧数（每帧都有2个track）: {consistent_frames}")

    # 保存结果
    filtered_df.to_csv(output_file_path, index=False)
    print(f"\n清洗后的数据已保存到: {output_file_path}")

    return filtered_df, output_file_path


# 使用示例
if __name__ == "__main__":
    # 只需要指定输入文件，输出文件会自动生成
    input_file = "Top_down_12mm_real.000_TrianOnly_2.analysis.csv"

    # 执行数据清洗
    filtered_data, output_path = filter_concurrent_tracks(input_file)

    # 显示清洗后的数据基本信息
    print(f"\n清洗后数据形状: {filtered_data.shape}")
    print(f"清洗后帧数范围: {filtered_data['frame_idx'].min()} - {filtered_data['frame_idx'].max()}")