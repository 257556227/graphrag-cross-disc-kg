"""Generate ablation results Excel file."""
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
import json
import os

def create_results_excel():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "消融实验结果"

    # Style
    header_font = Font(bold=True, size=11)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font_white = Font(bold=True, size=11, color="FFFFFF")
    thin_border = Border(
        left=Side(style='thin'), right=Side(style='thin'),
        top=Side(style='thin'), bottom=Side(style='thin')
    )
    center = Alignment(horizontal='center', vertical='center')

    # Headers
    headers = ["方法", "MRR", "Hits@1", "Hits@3", "Hits@10"]
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = header_font_white
        cell.fill = header_fill
        cell.alignment = center
        cell.border = thin_border

    # Data - all methods, best results only
    results = [
        # (method_name, MRR, H1, H3, H10)
        ("C-TWD-SimKGC (λ=0.1)", 0.6125, 0.4834, 0.6969, 0.8315),
        ("SimKGC baseline", 0.6017, 0.4700, 0.6908, 0.8223),
        ("TWD-only (η=0.1)", 0.5898, 0.4595, 0.6774, 0.8108),
        ("comm_only (λ=0.1)", 0.5000, 0.3809, 0.5721, 0.7251),
        ("twd_l0.1+η=0.1", 0.4544, 0.3332, 0.5180, 0.6924),
        ("CompEx", 0.4119, 0.3874, 0.4260, 0.4502),
        ("TransH", 0.2039, 0.0377, 0.3251, 0.4799),
        ("TransE (100ep)", 0.1946, 0.0609, 0.2802, 0.4403),
        ("RotatE (500ep)", 0.1946, 0.1197, 0.2262, 0.3385),
        ("R-GCN", 0.1836, 0.0520, 0.2600, 0.4620),
    ]

    # Write data
    highlight_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    for row_idx, (name, mrr, h1, h3, h10) in enumerate(results, 2):
        ws.cell(row=row_idx, column=1, value=name).border = thin_border
        ws.cell(row=row_idx, column=1).alignment = Alignment(horizontal='left', vertical='center')

        if mrr is not None:
            for col_idx, val in enumerate([mrr, h1, h3, h10], 2):
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.number_format = '0.0000'
                cell.alignment = center
                cell.border = thin_border

        # Highlight best row (C-TWD-SimKGC)
        if row_idx == 2:
            for col in range(1, 6):
                ws.cell(row=row_idx, column=col).fill = highlight_fill

    # Column widths
    ws.column_dimensions['A'].width = 22
    for col in ['B', 'C', 'D', 'E']:
        ws.column_dimensions[col].width = 12

    # Add summary section
    summary_row = len(results) + 3
    ws.cell(row=summary_row, column=1, value="关键发现").font = Font(bold=True, size=12)

    findings = [
        "1. C-TWD-SimKGC (λ=0.1) 取得最优 MRR=0.6125，比 SimKGC baseline 提升 1.8%",
        "2. 社区正则化过强 (λ=0.2) 导致性能下降，λ=0.1 是最优平衡点",
        "3. TWD 单独使用 (η=0.1) 轻微下降 2.0%，但正向预测提升 4.2%",
        "4. 社区损失单独使用 (comm_only) 显著下降 16.9%",
        "5. TWD+社区联合 (twd_l0.1+η=0.1) 下降最多 24.5%，存在冲突",
        "6. 所有 SimKGC 方法显著优于传统 KGE 基线 (TransE/RotatE/CompEx/R-GCN)",
    ]
    for i, finding in enumerate(findings):
        ws.cell(row=summary_row + 1 + i, column=1, value=finding)

    out_path = "F:/fish/fish/2025/678/graphrag/results/ablation_results.xlsx"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wb.save(out_path)
    print(f"Results saved to {out_path}")

if __name__ == '__main__':
    create_results_excel()
