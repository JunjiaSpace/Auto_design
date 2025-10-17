# exec(open('/hpc/home/junjiaru/junjia/AI_assisted/Automation_Scripts/Auto_v1.py').read())
# exec(open('./Auto_v1.py').read())

import matplotlib.pyplot as plt
import numpy as np
import math
import gdspy
import subprocess
from skillbridge import Workspace
import skillbridge
from skillbridge.client.translator import Symbol
import matplotlib

print("path of skillbridge:", skillbridge.__path__)
ws = Workspace.open()

# 迭代参数
n = 4  # 参数1: 螺旋匝数
arch_a = 30 # 参数2: 阿基米德螺线参数a
arch_b = 1 # 参数3: 阿基米德螺线参数b
start_x = 24 # 参数4: 起始点x坐标
start_y = 0 # 参数5: 起始点y坐标
line_width = 3 # 参数6: 线宽
num = '23' # 参数7：迭代序号，用来更新每次迭代产生的文件名

# 固定参数
VDD = 1.2
VB = 0.65
VCM = 0.65
CL = 400e-15

###### 生成八边形顶点
def find_intersection_with_ray(spiral_theta, spiral_r, start_point, angle_deg):
    start_x, start_y = start_point
    angle_rad = math.radians(angle_deg)
    
    for i in range(len(spiral_theta)-1):
        theta1, r1 = spiral_theta[i], spiral_r[i]
        theta2, r2 = spiral_theta[i+1], spiral_r[i+1]
        
        x1, y1 = r1 * math.cos(theta1), r1 * math.sin(theta1)
        x2, y2 = r2 * math.cos(theta2), r2 * math.sin(theta2)
        
        # 射线参数方程
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        dx = x2 - x1
        dy = y2 - y1
        
        denominator = cos_a * (-dy) - (-dx) * sin_a
        
        if abs(denominator) > 1e-10:
            t = ((x1 - start_x) * (-dy) - (y1 - start_y) * (-dx)) / denominator
            s = (cos_a * (y1 - start_y) - sin_a * (x1 - start_x)) / denominator
            
            if 0 <= s <= 1 and t > 1e-10:
                theta_intersect = theta1 + s * (theta2 - theta1)
                r_intersect = r1 + s * (r2 - r1)
                x_intersect = start_x + t * cos_a
                y_intersect = start_y + t * sin_a
                return (x_intersect, y_intersect)
    
    return None

def round_to_0_005(value):
    return round(value / 0.005) * 0.005

def waveform_to_vector(waveforms):
    vectors =[]
    global ws
    for wave in waveforms:
        y_wave = ws.dr.get_waveform_y_vec(wave)
        y_vec = []
        for i in range(ws.dr.vector_length(y_wave)):
            y_vec.append(ws.dr.get_elem(y_wave, i))
        vectors.append(y_vec)

    # x vector is same for all these y vector
    x_wave = ws.dr.get_waveform_x_vec(wave)
    x_vec = []
    for i in range(ws.dr.vector_length(x_wave)):
        x_vec.append(ws.dr.get_elem(x_wave, i))
        
    return vectors, x_vec

def amp_freq_curve(vout_p, vout_n, vin_p, vin_n):
    print("vout_p", vout_p[:10])
    print("type of vout_p", type(vout_p))
    print("vout_p[1]", vout_p[1])
    print("type of vout_p[1]", type(vout_p[1]))
    delta_vout = []
    delta_vin = []
    for i in range(len(vout_p)):
        delta_vout.append(vout_p[i] - vout_n[i])
        delta_vin.append(vin_p[i] - vin_n[i])
    amp_delta_vout = [np.sqrt((z.real)**2 + (z.imag)**2) for z in delta_vout]
    amp_delta_vin = [np.sqrt((z.real)**2 + (z.imag)**2) for z in delta_vin]
    epsilon = 1e-18
    # amp_delta_vin_safe = np.where(amp_delta_vin = 0, epsilon, amp_delta_vin)
    amp_db = []
    for i in range(len(amp_delta_vout)):
        amp_db.append(20 * np.log10(amp_delta_vout[i]/amp_delta_vin[i]))
    return amp_db

def calculate_spec(freq, amp_linear):
    """
    从线性增益-频率数据计算关键指标
    """
    
    # 转换为numpy数组
    freq = np.array(freq)
    amp_linear = np.array(amp_linear)
    
    max_gain_linear = np.max(amp_linear)
    max_gain_db = 10 * np.log10(max_gain_linear)
    max_gain_freq = freq[np.argmax(amp_linear)]
    
    bandwidth_3db = calculate_3db_bandwidth_linear(freq, amp_linear, max_gain_linear)
    ugb = calculate_ugb(freq, amp_linear)
    gbw = max_gain_linear * ugb if ugb is not None else None
    
    return {
        'max_gain_linear': max_gain_linear,
        'max_gain_db': max_gain_db,
        'max_gain_freq': max_gain_freq,
        'bandwidth_3db': bandwidth_3db,
        'unit_gain_bandwidth': ugb,
        'gain_bandwidth_product': gbw
    }

def calculate_3db_bandwidth_linear(freq, amp_linear, reference_gain_linear):
    """
    计算3dB带宽（线性增益版本）
    """
    # -3dB对应的线性增益 = 参考增益 / √2
    target_gain_linear = reference_gain_linear / np.sqrt(2)
    
    # 找到增益下降到目标值的频率
    for i in range(1, len(amp_linear)):
        if amp_linear[i] <= target_gain_linear:
            # 线性插值
            return np.interp(target_gain_linear, 
                           [amp_linear[i-1], amp_linear[i]], 
                           [freq[i-1], freq[i]])
    
    # 如果没有找到，返回最高频率
    return freq[-1]

def calculate_ugb(freq, amp_linear):
    """
    计算单位增益带宽（增益=1的频率）
    """
    # 检查是否有单位增益点
    if np.min(amp_linear) > 1 or np.max(amp_linear) < 1:
        return None
    
    # 找到增益穿过1的点
    for i in range(1, len(amp_linear)):
        if amp_linear[i] <= 1 and amp_linear[i-1] >= 1:
            # 线性插值找到精确的增益=1的频率
            return np.interp(1, 
                           [amp_linear[i-1], amp_linear[i]], 
                           [freq[i-1], freq[i]])
        elif amp_linear[i] >= 1 and amp_linear[i-1] <= 1:
            # 处理从下往上穿过1的情况
            return np.interp(1, 
                           [amp_linear[i-1], amp_linear[i]], 
                           [freq[i-1], freq[i]])
    
    return None


spiral_theta_segments = []
spiral_r_segments = []

for i in range(n):
    start_angle = i * 2 * math.pi
    end_angle = (i + 1) * 2 * math.pi
    theta_segment = np.linspace(start_angle, end_angle, 5000)
    r_segment = arch_a + arch_b * theta_segment
    
    spiral_theta_segments.append(theta_segment)
    spiral_r_segments.append(r_segment)

# 起始点
vertices = [(start_x, start_y)] # 顶点坐标
current_point = (start_x, start_y)

# 采样角度序列
angles = [90, 135, 180, 225, 270, 315, 0, 45]
# angles = [90, 180, 270, 0, 90]

for i in range(n):
    spiral_r = arch_a + arch_b * spiral_theta_segments[i]
    for angle in angles:
        next_point = find_intersection_with_ray(spiral_theta_segments[i], spiral_r, current_point, angle)
        if next_point:
            vertices.append(next_point)
            current_point = next_point

# 顶点坐标list
# vertices_new = [(round(float(x), 5), round(float(y), 5)) for x, y in vertices]  # 保留5位小数
vertices_float = [(float(x), float(y)) for x, y in vertices]  # 把folate64去掉
vertices_new = []
for point in vertices_float:
    x, y = point
    x_rounded = round(round_to_0_005(x), 3)
    y_rounded = round(round_to_0_005(y), 3)
    vertices_new.append((x_rounded, y_rounded))

# 画pin
# 判断最后一条边是否与坐标轴垂直，并处理vertices_new
last_point = vertices_new[-1]  # 最后一个点
second_last_point = vertices_new[-2]  # 倒数第二个点

last_x, last_y = last_point
second_last_x, second_last_y = second_last_point

# 判断x值或y值是否相同
x_same = (last_x == second_last_x)
y_same = (last_y == second_last_y)

# 如果没有相同的（x和y都不相同），则删除最后一个点
if not (x_same or y_same):
    removed_point = vertices_new.pop()  # 删除最后一个点

# 从vertices中找出具有相同x或y坐标的点，在指定的垂直于坐标轴的边上话via和pin
same_x_points = []
same_y_points = []
x_coords = [x for x, y in vertices_new]
y_coords = [y for x, y in vertices_new]
for i, (x, y) in enumerate(vertices_new):
    if x_coords.count(x) > 1:
        same_x_points.append((i, (x, y)))
    if y_coords.count(y) > 1:
        same_y_points.append((i, (x, y)))

n_pairs = 0.5 * len(same_y_points)
if n_pairs % 2 == 0:
    target_pair_index  = n_pairs//2
else:
    target_pair_index  = n_pairs//2 + 1
target_p_index = int(2 * (target_pair_index - 1))
i, target_p1 = same_y_points[target_p_index]
target_p1_x, target_p_y = target_p1
i, target_p2 = same_y_points[target_p_index + 1]
target_p2_x, target_p_y = target_p2
tap_y = target_p_y
tap_x = 0
tap_x_round = round(tap_x, 10)
tap_y_round = round(tap_y, 10)
# test
# print vertices and vertices_new
# 绘制八边形 in vertices_new，比较螺旋线和螺旋八边形的位置关系
# print("vertices", vertices)  # np.float64()
# print("vertices_new", vertices_new)
# print("vertices_new_1", vertices_new[1])
# plt.figure(figsize=(10, 10))
# octagon_x_new = [v[0] for v in vertices_new]
# octagon_y_new = [v[1] for v in vertices_new]
# plt.plot(octagon_x, octagon_y, 'red', linewidth=2, marker='o', label='luoxuan')
# plt.axis('equal')
# plt.grid(True, alpha=0.3)
# plt.legend()
# plt.show()

###### 生成Layout
lib = gdspy.GdsLibrary()
# Inductor
path_points = vertices_new
inductor = gdspy.FlexPath(path_points, line_width, layer=38, datatype=40) # M8
# print('path_points:', path_points)

# tap
if tap_y_round > 0:
    tap_end_y = tap_y_round - 0.5 * line_width
    tap_start_y = tap_y_round + 25
    pin_tap_left_y = tap_start_y - line_width
    label_tap_y = tap_start_y - 0.5 * line_width
else:
    tap_end_y = tap_y_round + 0.5 * line_width
    tap_start_y = tap_y_round - 25
    pin_tap_left_y = tap_start_y + line_width
    label_tap_y = tap_start_y + 0.5 * line_width
tap_end_x = tap_x_round
tap_start_x = tap_x_round
label_tap_x = tap_x_round
pin_tap_right_x = tap_x_round + 0.5 * line_width
pin_tap_left_x = tap_x_round - 0.5 * line_width
pin_tap_right_y = tap_start_y
tap_end = (tap_end_x, tap_end_y)
tap_start = (tap_start_x, tap_start_y)  # longer
tap_points = [tap_start, tap_end]
tap = gdspy.FlexPath(tap_points, line_width, layer=39, datatype=60) # M9 drw (metal_tap)
# pin_tap = gdspy.Rectangle((pin_tap_left_x, pin_tap_left_y), (pin_tap_right_x, pin_tap_right_y), layer=139) # M9 pin (pin_tap)
label_tap = gdspy.Label("TAP", (label_tap_x, label_tap_y), "nw", layer=127, texttype=0) # text drw (label_tap)

# via
via_right_x = pin_tap_right_x
via_right_y = tap_y_round + 0.5 * line_width
via_left_x = pin_tap_left_x
via_left_y = tap_y_round - 0.5 * line_width
via_1 = gdspy.Rectangle((via_left_x, via_left_y), (via_right_x, via_right_y), layer=58, datatype=60) # VIA8 (via of M8 and M9)

# start and end of inductor
# 没有考虑特殊的平行情况
first_point = vertices_new[0]
first_x = first_point[0]
first_y = first_point[1]
# pin_start_right_x = first_x + 0.5 * line_width
# pin_start_right_y = first_y + line_width
# pin_start_left_x = first_x - 0.5 * line_width
# pin_start_left_y = first_y
# label_tap = gdspy.Label("TAP", (label_tap_x, label_tap_y), "nw", layer=127, texttype=0) # text drw (label_tap)
label_pin_start_x = first_x +25
label_pin_start_y = first_y + 0.5 * line_width
first_tap_x_1 = first_x - 0.5 * line_width
first_tap_x_2 = label_pin_start_x + 0.5 * line_width
first_tap_points = [(first_tap_x_1, label_pin_start_y), (first_tap_x_2, label_pin_start_y)]
first_tap = gdspy.FlexPath(first_tap_points, line_width, layer=39, datatype=60) # M9 drw (metal_tap)
# pin_start = gdspy.Rectangle((pin_start_left_x, pin_start_left_y), (pin_start_right_x, pin_start_right_y), layer=138) # M8 pin (pin_start)
label_pin_start = gdspy.Label("S", (label_pin_start_x, label_pin_start_y), "nw", layer=127, texttype=0) # text drw (label_pin_start)
via_2 = gdspy.Rectangle((first_x - 0.5 * line_width, first_y), (first_x + 0.5 * line_width, first_y + line_width), layer=58, datatype=60)

last_point = vertices_new[-1]
last_x = last_point[0]
last_y = last_point[1]
# pin_end_right_x = last_x
# pin_end_right_y = last_y + 0.5 * line_width
# pin_end_left_x = last_x - line_width
# pin_end_left_y = last_y - 0.5 * line_width
label_pin_end_x = last_x - 0.5 * line_width
label_pin_end_y = last_y
# pin_end = gdspy.Rectangle((pin_end_left_x, pin_end_left_y), (pin_end_right_x, pin_end_right_y), layer=138) # M8 pin (pin_end)
label_pin_end = gdspy.Label("P", (label_pin_end_x, label_pin_end_y), "nw", layer=127, texttype=0) # text drw (label_pin_end)

OCTAGONAL_IND = 'OCTAGONAL_IND_' + num
OCTAGONAL_IND_gds = OCTAGONAL_IND + '.gds'
cell = gdspy.Cell(OCTAGONAL_IND)

# 添加到单元
cell.add(inductor)
cell.add(tap)
cell.add(via_1)
cell.add(via_2)
cell.add(first_tap)

# cell.add(label_tap)
# cell.add(pin_tap)
# cell.add(label_pin_start)
# cell.add(pin_end)
# cell.add(label_pin_end)

# 创建GDSII库并添加单元
# lib = gdspy.GdsLibrary()

lib.add(cell)
lib.write_gds(OCTAGONAL_IND_gds)
print("GDSII file 'octagonal_ind_" + num + ".gds' created.")

# modify the run_streamin.il for each iteration, to translate GDSⅡ to layout
file_path = './run_streamin.il'
with open(file_path, 'r') as file:
    lines = file.readlines()
new_content = 'xstInSetField(\'strmFile "/hpc/home/junjiaru/junjia/AI_assisted/' + OCTAGONAL_IND_gds + '")\n'
lines[1] = new_content  # 第3行对应索引为2
with open(file_path, 'w') as file:
    file.writelines(lines)

# GDSⅡ translate into Layout
try:
    result = subprocess.run(['virtuoso', '-nograph', '-restore', './run_streamin.il'], timeout = 15)
except subprocess.TimeoutExpired:
    print(f"{OCTAGONAL_IND_gds} has been translated into Layout.")

# merge pin_layout and OCTAGONAL_IND_layout
cell1 = ws.db.open_cell_view_by_type("test_for_auto", "OCTAGONAL_IND_GDS", "layout", "maskLayout", "a") 
cell2 = ws.db.open_cell_view_by_type("test_for_auto", OCTAGONAL_IND, "layout", "maskLayout", "a") 
inst1 = ws.db.create_inst(cell2, cell1, "OCTAGONAL_IND_GDS_Inst", (0, 0), "R0")
ws.db.save(cell2)

# new folder in emx_work
try:
    result = subprocess.run(['mkdir', 'EMX_work/test_for_auto_'+OCTAGONAL_IND+'.work', '-p'])
except subprocess.TimeoutExpired:
    print(f"New folder EMX_work/test_for_auto_{OCTAGONAL_IND} has been created.")

# new file in EMX_work/test_for_auto_OCTAGONAL_IND
try:
    result = subprocess.run(['touch', 
                             'EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/emxmsg.log', 
                             'EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/playback_' + OCTAGONAL_IND + '_sim.scs'])
except subprocess.TimeoutExpired:
    print(f"New files emxmsg.log and sim.scs in test_for_auto_{OCTAGONAL_IND} has been created.")

# copy and modify the sim.scs
source = './sim.scs'
dest = '/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/playback_' + OCTAGONAL_IND + '_sim.scs'
with open(source, 'r', encoding='utf-8') as source_file, \
open(dest, 'w', encoding='utf-8') as dest_file:
    dest_file.write(source_file.read())
with open(dest, 'r') as file:
    lines = file.readlines()
lines[2] = 'model spar nport file="/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/' + OCTAGONAL_IND + '.s3p"\n'
with open(dest, 'w') as file:
    file.writelines(lines)

# modify the run_streamout.il for each iteration, to translate GDSⅡ into layout
file_path = './run_streamout.il'
with open(file_path, 'r') as file:
    lines = file.readlines()
lines[1] = 'xstSetField(\'strmFile "/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/' + OCTAGONAL_IND_gds + '")\n'  # 第3行对应索引为2
lines[2] = 'xstSetField(\'topCell "' + OCTAGONAL_IND + '")\n'
lines[3] = 'xstSetField(\'logFile "/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/strmOut.log")\n'
with open(file_path, 'w') as file:
    file.writelines(lines)

# translate the merged layout into GDSⅡ
try:
    result = subprocess.run(['virtuoso', '-nograph', '-restore', './run_streamout.il'], timeout=20)
except subprocess.TimeoutExpired:
    print(f"Merged {OCTAGONAL_IND} has been translated into GDSⅡ.")

# modify the run_emx.sh for each iteration, to complete emx simulation
file_path = './run_emx.sh'
with open(file_path, 'r') as file:
    lines = file.readlines()
lines[2] = 'GDS_FILE="/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND+ '.work/' + OCTAGONAL_IND + '.gds"\n'
lines[3] = 'INDUCTOR_NAME="' + OCTAGONAL_IND + '"\n'
lines[5] = 'WORK_DIR="/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work"\n'
lines[20] = '$WORK_DIR/' + OCTAGONAL_IND + '.y \\\n'
lines[22] = '$WORK_DIR/' + OCTAGONAL_IND + '.s3p\n'
with open(file_path, 'w') as file:
    file.writelines(lines)

try:
    result = subprocess.run(['./run_emx.sh'], timeout=20)
except subprocess.TimeoutExpired:
    print(f"EMX simulation of {OCTAGONAL_IND} has been completed.")

file_path = '/hpc/home/junjiaru/simulation/test_for_auto/Driver_Tcoil_sim/maestro/results/maestro/ExplorerRun.0/1/test_Driver_Tcoil_sim_1/netlist/netlist'
with open(file_path, 'r') as file:
    lines = file.readlines()
new_content = '        file="/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_' + OCTAGONAL_IND + '.work/' + OCTAGONAL_IND + '.s3p"\n'
lines[43231] = new_content
lines[43233] = new_content
with open(file_path, 'w') as file:
    file.writelines(lines)

# set simulator
ws['simulator'](Symbol('spectre'))
# set schematic
ws['design']('/hpc/home/junjiaru/simulation/test_for_auto/Driver_Tcoil_sim/maestro/results/maestro/ExplorerRun.0/1/test_Driver_Tcoil_sim_1/netlist/netlist')
# set model file
ws['modelFile']('/hpc/Tech.ori/TSMC/tsmcN28/1P9M_6X1Z1U/models/spectre/toplevel.scs top_tt')

# ws['analysis'](Symbol('tran'), '?stop', '10u')  # tran correct
# ws['envOption'](Symbol('analysisOrder'), ['tran'])
ws['analysis'](Symbol('ac'), '?start', '1', '?stop', '10000G', 'dec', '20', 'save', 'all') # ac 每十倍频程20个点
ws['envOption'](Symbol('analysisOrder'), ['ac'])
ws['desVar']("VDD", VDD)
ws['desVar']("VB", VB)
ws['desVar']("VCM", VCM)
ws['desVar']("CL", CL)
ws['save'](Symbol('v'), "/VOUT+", "/VOUT-", "/VIN+", "/VIN-")
ws['temp'](27)
ws['run']()

# try: run the script with potential error, if wrong, print the 'unexpected' sentence.
try:
    # ws['selectResult'](Symbol('tran'))
    ws['selectResult'](Symbol('ac'))
    print('Successful ac_' + num + ' simulation.')
except:
    print('Wrong with the simulation.')

# Obtain all waveforms
vout_p = ws.get.data("/VOUT+") 
vout_n = ws.get.data("/VOUT-")  
vin_p = ws.get.data("/VIN+")    
vin_n = ws.get.data("/VIN-")    

# Check
print("vout_p: ", vout_p)
print("Type of vout_p: ", type(vout_p))

# extract waveforms
waveforms = [vout_p, vout_n, vin_p, vin_n]

# plot
vec, freq = waveform_to_vector(waveforms)
# print("vout_p[1]:", vec[0][1])
# print("type of vec:", type(vec))
# print("type of vout_p:", type(vec[0]))
# print("type of vout_p[1]:", type(vec[0][1]))
# print("Frequency:", freq[:20])

amp = amp_freq_curve(vec[0], vec[1], vec[2], vec[3])
print("amp:", amp)
# print("len of amp_db:", len(amp_db))
# print("freq:", freq)
# print("len of freq:", len(freq))
plt.xlim(1, 10000e9)
plt.ylim(-5, 10)
plt.semilogx(freq, amp)
plt.savefig('./Pics_saved/test/sim_ac_' + num + '.png', dpi=300, bbox_inches='tight')

# spec
spec = calculate_spec(freq, amp)
print("Amplifier Response Analysis Results:")
print(f"Maximum Gain (Linear): {spec['max_gain_linear']}")
print(f"Maximum Gain (dB): {spec['max_gain_db']} dB")
print(f"Maximum Gain Frequency: {spec['max_gain_freq']} Hz")
print(f"3dB Bandwidth: {spec['bandwidth_3db']} Hz")
print(f"Unit Gain Bandwidth: {spec['unit_gain_bandwidth']} Hz")
print(f"Gain Bandwidth Product: {spec['gain_bandwidth_product']}")

print("All completed.")
# exec(open('./Auto_v1.py').read())