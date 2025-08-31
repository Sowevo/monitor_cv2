import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory, Response
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import uuid
import threading
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# 确保上传目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 全局变量存储分析进度
analysis_progress = {}

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def cleanup_old_files(max_files=3):
    """清理uploads目录，只保留最新的max_files个文件"""
    try:
        upload_folder = app.config['UPLOAD_FOLDER']
        if not os.path.exists(upload_folder):
            return
        
        # 获取所有文件及其修改时间
        files = []
        for filename in os.listdir(upload_folder):
            file_path = os.path.join(upload_folder, filename)
            if os.path.isfile(file_path):
                # 获取文件修改时间
                mtime = os.path.getmtime(file_path)
                files.append((filename, mtime, file_path))
        
        # 按修改时间排序（最新的在前）
        files.sort(key=lambda x: x[1], reverse=True)
        
        # 删除多余的文件
        if len(files) > max_files:
            files_to_delete = files[max_files:]
            for filename, mtime, file_path in files_to_delete:
                try:
                    os.remove(file_path)
                    print(f"已删除旧文件: {filename}")
                except Exception as e:
                    print(f"删除文件失败 {filename}: {e}")
            
            print(f"清理完成，保留了 {max_files} 个最新文件")
        else:
            print(f"当前文件数量: {len(files)}，无需清理")
            
    except Exception as e:
        print(f"清理文件时出错: {e}")

def detect_motion(video_path, progress_callback=None):
    """检测视频中的运动变化 - 优化版本"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None, "无法打开视频文件"
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    # 获取视频的宽高
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 优化后的检测参数
    min_area = 500          # 增加最小面积阈值
    max_area = 200000        # 添加最大面积限制
    min_motion_intensity = 20  # 最小变动强度
    time_window = 5.0       # 时间窗口（秒）- 增加到5秒，支持持续运动
    spatial_threshold = 30   # 空间距离阈值（像素）
    
    motion_events = []
    motion_frames = []
    prev_frame = None
    frame_count = 0
    
    print(f"开始分析视频: {total_frames} 帧, {fps} FPS, 时长: {duration:.2f}秒")
    print(f"检测参数: 最小面积={min_area}, 最大面积={max_area}, 强度阈值={min_motion_intensity}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if prev_frame is None:
            prev_frame = gray
            frame_count += 1
            continue
        
        # 计算帧差
        frame_delta = cv2.absdiff(prev_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        
        # 形态学操作 - 优化参数
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.dilate(thresh, None, iterations=1)
        
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 智能运动检测
        motion_areas = []
        total_motion_area = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # 面积过滤
            if area < min_area or area > max_area:
                continue
            
            # 计算变动强度（轮廓周长与面积的比例）
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                intensity = area / perimeter
                if intensity < min_motion_intensity:
                    continue
            
            # 获取边界框
            x, y, w, h = cv2.boundingRect(contour)
            
            # 计算边界框的宽高比，过滤掉过于细长的区域
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            if aspect_ratio > 10:  # 宽高比超过10:1的忽略
                continue
            
            motion_areas.append({
                'x': x, 'y': y, 'width': w, 'height': h,
                'area': area,
                'intensity': intensity,
                'perimeter': perimeter
            })
            total_motion_area += area
        
        # 只有当总变动面积达到一定阈值时才认为有显著变动
        if motion_areas and total_motion_area > min_area * 2:
            current_time = frame_count / fps
            
            # 智能区域合并
            merged_areas = merge_overlapping_areas(motion_areas, spatial_threshold)
            
            motion_events.append({
                'frame': frame_count,
                'time': current_time,
                'timestamp': f"{int(current_time//60):02d}:{int(current_time%60):02d}",
                'areas': merged_areas,
                'total_area': total_motion_area
            })
            
            motion_frames.append({
                'frame': frame_count,
                'time': current_time,
                'areas': merged_areas,
                'total_area': total_motion_area
            })
        
        prev_frame = gray
        frame_count += 1
        
        # 每处理100帧更新进度
        if frame_count % 100 == 0:
            progress = frame_count / total_frames * 100
            print(f"已处理 {frame_count}/{total_frames} 帧 ({progress:.1f}%)")
            if progress_callback:
                progress_callback(progress)
    
    cap.release()
    
    # 后处理优化：合并相近时间的变动事件
    print(f"检测到 {len(motion_events)} 个原始变动事件，开始优化...")
    optimized_events = optimize_motion_events(motion_events, time_window, spatial_threshold)
    print(f"优化后剩余 {len(optimized_events)} 个变动事件")
    
    return {
        'total_frames': total_frames,
        'fps': fps,
        'duration': duration,
        'width': width,
        'height': height,
        'motion_events': optimized_events,
        'motion_frames': motion_frames,
        'detection_params': {
            'min_area': min_area,
            'max_area': max_area,
            'min_intensity': min_motion_intensity,
            'time_window': time_window,
            'spatial_threshold': spatial_threshold
        }
    }, None
    
    # 合并相近的运动事件
    merged_events = []
    if motion_events:
        current_event = motion_events[0].copy()
        
        for event in motion_events[1:]:
            if event['time'] - current_event['time'] < 2.0:  # 2秒内的运动合并为一个事件
                current_event['end_time'] = event['time']
                current_event['end_timestamp'] = event['timestamp']
            else:
                if 'end_time' not in current_event:
                    current_event['end_time'] = current_event['time']
                    current_event['end_timestamp'] = current_event['timestamp']
                merged_events.append(current_event)
                current_event = event.copy()
        
        # 添加最后一个事件
        if 'end_time' not in current_event:
            current_event['end_time'] = current_event['time']
            current_event['end_timestamp'] = current_event['timestamp']
        merged_events.append(current_event)
    
    return {
        'total_frames': total_frames,
        'fps': fps,
        'duration': duration,
        'motion_events': merged_events,
        'motion_frames': motion_frames
    }, None

def merge_overlapping_areas(areas, spatial_threshold):
    """合并重叠或相近的变动区域"""
    if not areas:
        return areas
    
    merged = []
    used = [False] * len(areas)
    
    for i, area1 in enumerate(areas):
        if used[i]:
            continue
            
        current_group = [area1]
        used[i] = True
        
        # 查找与当前区域相近的其他区域
        for j, area2 in enumerate(areas[i+1:], i+1):
            if used[j]:
                continue
                
            # 计算两个区域的距离
            distance = calculate_area_distance(area1, area2)
            if distance <= spatial_threshold:
                current_group.append(area2)
                used[j] = True
        
        # 合并当前组的所有区域
        if len(current_group) > 1:
            merged_area = merge_area_group(current_group)
            merged.append(merged_area)
        else:
            merged.append(area1)
    
    return merged

def calculate_area_distance(area1, area2):
    """计算两个区域中心点之间的距离"""
    center1_x = area1['x'] + area1['width'] / 2
    center1_y = area1['y'] + area1['height'] / 2
    center2_x = area2['x'] + area2['width'] / 2
    center2_y = area2['y'] + area2['height'] / 2
    
    return ((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) ** 0.5

def merge_area_group(areas):
    """合并一组区域为一个大的区域"""
    if not areas:
        return None
    
    min_x = min(area['x'] for area in areas)
    min_y = min(area['y'] for area in areas)
    max_x = max(area['x'] + area['width'] for area in areas)
    max_y = max(area['y'] + area['height'] for area in areas)
    
    total_area = sum(area['area'] for area in areas)
    avg_intensity = sum(area.get('intensity', 0) for area in areas) / len(areas)
    
    return {
        'x': min_x,
        'y': min_y,
        'width': max_x - min_x,
        'height': max_y - min_y,
        'area': total_area,
        'intensity': avg_intensity,
        'merged_from': len(areas)
    }

def optimize_motion_events(events, time_window, spatial_threshold):
    """优化变动事件，合并时间窗口内的变动，支持持续运动"""
    if not events:
        return events
    
    # 按时间排序
    events.sort(key=lambda x: x['time'])
    
    optimized = []
    i = 0
    
    while i < len(events):
        current_event = events[i]
        merged_events = [current_event]
        
        # 查找时间窗口内的其他事件
        j = i + 1
        while j < len(events) and events[j]['time'] - current_event['time'] <= time_window:
            # 时间窗口内的事件直接合并，不考虑空间距离
            merged_events.append(events[j])
            j += 1
        
        if len(merged_events) > 1:
            # 合并事件
            optimized_event = merge_motion_events(merged_events)
            optimized.append(optimized_event)
            i = j  # 跳过已合并的事件
        else:
            # 即使是单个事件，也要添加持续时间信息
            current_event['end_time'] = current_event['time']
            current_event['duration'] = 0
            optimized.append(current_event)
            i += 1
    
    return optimized

def is_spatially_close(event1, event2, threshold):
    """检查两个变动事件在空间上是否接近"""
    # 计算两个事件中心点的距离
    center1_x = sum(area['x'] + area['width']/2 for area in event1['areas']) / len(event1['areas'])
    center1_y = sum(area['y'] + area['height']/2 for area in event1['areas']) / len(event1['areas'])
    
    center2_x = sum(area['x'] + area['width']/2 for area in event2['areas']) / len(event2['areas'])
    center2_y = sum(area['y'] + area['height']/2 for area in event2['areas']) / len(event2['areas'])
    
    distance = ((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) ** 0.5
    return distance <= threshold

def merge_motion_events(events):
    """合并多个变动事件为一个事件，支持持续运动"""
    if not events:
        return None
    
    # 合并时间范围
    start_time = min(event['time'] for event in events)
    end_time = max(event['time'] for event in events)
    duration = end_time - start_time
    
    # 合并所有区域
    all_areas = []
    for event in events:
        all_areas.extend(event['areas'])
    
    # 合并重叠区域
    merged_areas = merge_overlapping_areas(all_areas, 30)
    
    # 计算总变动面积
    total_area = sum(area['area'] for area in merged_areas)
    
    # 判断是否为持续运动
    is_continuous = duration > 2.0  # 超过2秒认为是持续运动
    
    return {
        'frame': events[0]['frame'],
        'time': start_time,
        'end_time': end_time,
        'timestamp': f"{int(start_time//60):02d}:{int(start_time%60):02d}",
        'end_timestamp': f"{int(end_time//60):02d}:{int(end_time%60):02d}",
        'areas': merged_areas,
        'total_area': total_area,
        'merged_from': len(events),
        'duration': duration,
        'is_continuous': is_continuous,
        'description': f"{'持续运动' if is_continuous else '瞬时变动'} ({duration:.1f}秒)"
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': '没有选择文件'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if file and allowed_file(file.filename):
        # 生成唯一文件名
        file_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        file_ext = filename.rsplit('.', 1)[1].lower()
        new_filename = f"{file_id}.{file_ext}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], new_filename)
        
        file.save(file_path)
        
        # 清理旧文件，只保留最新的3个
        cleanup_old_files(3)
        
        # 分析视频
        print(f"开始分析视频: {file_path}")
        result, error = detect_motion(file_path)
        
        if error:
            return jsonify({'error': error}), 500
        
        # 保存分析结果
        result['video_path'] = new_filename
        result['original_filename'] = filename
        
        return jsonify(result)
    
    return jsonify({'error': '不支持的文件格式'}), 400

@app.route('/upload_with_progress', methods=['POST'])
def upload_video_with_progress():
    """带进度反馈的视频上传和分析"""
    if 'video' not in request.files:
        return jsonify({'error': '没有选择文件'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if file and allowed_file(file.filename):
        # 生成任务ID
        task_id = str(uuid.uuid4())
        
        # 初始化进度
        analysis_progress[task_id] = {
            'progress': 0,
            'status': 'processing',
            'message': '开始分析视频...'
        }
        
        # 生成唯一文件名
        file_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        file_ext = filename.rsplit('.', 1)[1].lower()
        new_filename = f"{file_id}.{file_ext}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], new_filename)
        
        file.save(file_path)
        
        # 清理旧文件，只保留最新的3个
        cleanup_old_files(3)
        
        # 在后台线程中分析视频
        def analyze_video():
            try:
                def progress_callback(progress):
                    analysis_progress[task_id]['progress'] = progress
                    analysis_progress[task_id]['message'] = f'正在分析视频... {progress:.1f}%'
                
                result, error = detect_motion(file_path, progress_callback)
                
                if error:
                    analysis_progress[task_id]['status'] = 'error'
                    analysis_progress[task_id]['message'] = error
                else:
                    # 分析完成，返回变动数据供前端绘制标记
                    analysis_progress[task_id]['status'] = 'completed'
                    analysis_progress[task_id]['progress'] = 100
                    analysis_progress[task_id]['message'] = '分析完成，已提取变动数据'
                    analysis_progress[task_id]['result'] = {
                        'video_path': new_filename,
                        'original_filename': filename,
                        **result
                    }
            except Exception as e:
                analysis_progress[task_id]['status'] = 'error'
                analysis_progress[task_id]['message'] = str(e)
        
        # 启动后台线程
        thread = threading.Thread(target=analyze_video)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'task_id': task_id,
            'status': 'started',
            'message': '开始分析视频'
        })
    
    return jsonify({'error': '不支持的文件格式'}), 400

@app.route('/video/<filename>')
def serve_video(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/progress/<task_id>')
def get_progress(task_id):
    """获取分析进度"""
    if task_id in analysis_progress:
        return jsonify(analysis_progress[task_id])
    return jsonify({'progress': 0, 'status': 'not_found'})

@app.route('/config', methods=['GET', 'POST'])
def get_config():
    """获取或设置检测配置"""
    if request.method == 'GET':
        return jsonify({
            'min_area': 800,
            'max_area': 50000,
            'min_motion_intensity': 40,
            'time_window': 1.0,
            'spatial_threshold': 50,
            'description': {
                'min_area': '最小变动面积（像素）',
                'max_area': '最大变动面积（像素）',
                'min_motion_intensity': '最小变动强度',
                'time_window': '时间合并窗口（秒）',
                'spatial_threshold': '空间合并阈值（像素）'
            }
        })
    else:
        # POST请求可以用于动态调整参数
        data = request.get_json()
        # 这里可以实现动态参数调整
        return jsonify({'message': '配置更新成功'})



if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)
