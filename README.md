# Quy hoạch vị trí cơ sở

Gom nhu cầu theo ô H3, tính thời gian đi đường giữa cơ sở và ô nhu cầu, rồi giải mô hình CMCLP để tối đa hóa nhu cầu được phục vụ theo giới hạn công suất. Các bước xử lý chạy cục bộ và không cần khóa API.

## Đầu vào

Đặt tệp trong `data/input/` hoặc đổi đường dẫn trong [config/planning.yaml](config/planning.yaml). Dùng dữ liệu tổng hợp hoặc giả lập.

| Tệp | Nội dung |
| --- | --- |
| `demand_points.csv` | `latitude`, `longitude`, `demand` (lượng nhu cầu tổng hợp tại điểm lưới). H3 xuất tâm ô và tổng nhu cầu. |
| `study_boundary.geojson`, `areas.geojson` | Ranh giới nghiên cứu và phân vùng theo WGS84. Tệp phân vùng cần `area_id`, `area_name`. |
| `facilities.csv` | `facility_id`, `name`, `latitude`, `longitude`, `current_vehicles`, `is_existing`, `is_candidate`. Có thể thêm `max_vehicles`. |
| `road_network.graphml` | Mạng đường có hướng theo WGS84, cạnh có `highway` và `length` (m). Có thể dùng tệp OSM PBF cục bộ nếu đã cài `osmium`. |

## Chạy

Dùng Python 3.11 trở lên.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py all
```

Các lệnh `h3`, `od` và `cmclp` lần lượt tạo bảng nhu cầu, tính ma trận thời gian và giải các kịch bản S0–S3. Lệnh `od` chạy cả bước H3. Tính riêng cự ly đường chim bay bằng `python main.py haversine 0 0 0 1`. Kết quả được ghi vào `outputs/`.
