import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Đọc dữ liệu
file_path = './comparison_results/summary_results.csv'
df = pd.read_csv(file_path)

# 2. Tiền xử lý
scale_map = {'10x': '10x → 40x', '20x': '20x → 40x'}
df['Scale_New'] = df['Scale'].map(scale_map)

dataset_order = ['BCSS-WSSS', 'LUAD-HistoSeg']
df['Dataset'] = pd.Categorical(df['Dataset'], categories=dataset_order, ordered=True)
df = df.sort_values(['Dataset', 'Scale_New'])

df['Group_Idx'] = df.groupby(['Dataset', 'Scale_New'], sort=False).ngroup()

# 3. Cấu hình phong cách học thuật
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

metrics = {
    'PSNR': r'PSNR $\uparrow$', 
    'SSIM': r'SSIM $\uparrow$', 
    'FSIM': r'FSIM $\uparrow$', 
    'GMSD': r'GMSD $\downarrow$'
}
metric_keys = list(metrics.keys())

# THAY ĐỔI TẠI ĐÂY: Chuyển thành 1 hàng, 4 cột và kéo dài chiều ngang figsize
fig, axes = plt.subplots(1, 4, figsize=(22, 6)) 
axes = axes.flatten()

for i, m_key in enumerate(metric_keys):
    ax = axes[i]
    
    barplot = sns.barplot(
        data=df,
        x='Group_Idx',
        y=m_key,
        hue='Method',
        ax=ax,
        palette='Set2',
        edgecolor='black',
        linewidth=0.8
    )
    
    for p in barplot.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(format(height, '.2f'), 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='center', 
                        xytext=(0, 7), # Giảm nhẹ khoảng cách text
                        textcoords='offset points',
                        fontsize=8, fontweight='bold')
    
    ax.set_title(metrics[m_key], fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Score' if i == 0 else '') # Chỉ hiện nhãn trục Y ở biểu đồ đầu tiên cho gọn
    ax.set_xlabel('') 
    
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(['10x → 40x', '20x → 40x', '10x → 40x', '20x → 40x'], fontsize=9)
    
    y_pos = -0.15 
    ax.text(0.5, y_pos, 'BCSS-WSSS', transform=ax.get_xaxis_transform(), 
            ha='center', va='top', fontsize=10, fontweight='bold')
    ax.text(2.5, y_pos, 'LUAD-HistoSeg', transform=ax.get_xaxis_transform(), 
            ha='center', va='top', fontsize=10, fontweight='bold')

    ax.set_ylim(0, df[m_key].max() * 1.25)
    ax.axvline(x=1.5, color='red', linestyle='--', alpha=0.8, linewidth=2)
    
    # Xóa chú thích mặc định trên từng subplot
    if ax.get_legend(): ax.get_legend().remove()

# Căn chỉnh Legend nằm ngang trên cùng toàn bộ biểu đồ
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=len(labels), title='Method')

plt.tight_layout()
# Điều chỉnh khoảng trống phía trên để không đè vào Legend
plt.subplots_adjust(top=0.85, bottom=0.2) 

# 4. Lưu ảnh
save_path = './comparison_results/final_comparison_row'
plt.savefig(save_path + '.png', dpi=300, bbox_inches='tight')
plt.savefig(save_path + '.pdf', bbox_inches='tight')

print(f"Đã lưu biểu đồ hàng ngang tại: {save_path}.png và .pdf")