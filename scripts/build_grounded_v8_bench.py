"""
Builds the Zero-Leakage, Evidence-Complete Bilingual Blind Benchmark `Grounded-v8`
(240 questions across 16 unseen independent domain documents — 8 VI + 8 EN).

Designed jointly by GPT XHigh + Neon XHigh + 5 Research Subagents to eliminate
Grounded-v7's blind spots and strictly stress-test neural vs deterministic lifts:
  1. paraphrase_semantic (40q): Low lexical overlap synonym/paraphrase retrieval
  2. multihop_bridge     (40q): True 2-hop & 3-hop entity bridges (same-doc + cross-doc)
  3. atomic_clause_nli   (40q): Mixed affirmative+negative clauses, conjunctions, nuanced NLI
  4. hard_oos            (35q): Unseen entity/version codes, missing attributes, unit traps
  5. multispan_compare   (35q): Multi-span (2-fact) extraction, numeric comparisons, twin-year versions
  6. multiturn_coref     (30q): 10 x 3-turn dialogues with ellipsis, pronoun shift & bridge follow-ups
  7. noaccent_crosslang  (20q): Accentless Vietnamese + VI<->EN cross-lingual retrieval

Output: `tests/benchmarks/grounded_v8_benchmark.json` (100% verbatim-verified + SHA-256 locked).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "tests" / "benchmarks" / "grounded_v8_benchmark.json"


DOCUMENTS: List[Dict[str, str]] = [
    {
        "doc_id": "v8_doc_solar_2024",
        "family": "solar_microgrid",
        "lang": "vi",
        "name": "Tai_lieu_Luoi_dien_Mat_troi_2024.md",
        "text": """# Báo cáo Kỹ thuật Lưới điện Mặt trời Độc lập 2024

## 1. Thông số Biến tần và Lưu trữ
Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW.
Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2024 có dung lượng khả dụng 60 kWh và tuổi thọ thiết kế 4,000 chu kỳ sạc xả.

## 2. Quy định Đấu nối và Bảo trì
Đơn vị vận hành bắt buộc thực hiện kiểm định cách điện mỗi 6 tháng một lần và lưu nhật ký đo đạc nội bộ.
Biến tần Helios-K1 hỗ trợ giám sát qua giao thức Modbus RTU và không hỗ trợ cập nhật phần mềm tự động từ xa qua Internet.
""",
    },
    {
        "doc_id": "v8_doc_solar_2026",
        "family": "solar_microgrid",
        "lang": "vi",
        "name": "Tai_lieu_Luoi_dien_Mat_troi_2026.md",
        "text": """# Báo cáo Kỹ thuật Lưới điện Mặt trời Độc lập 2026

## 1. Thông số Biến tần và Lưu trữ
Hệ thống lưới điện siêu nhỏ bản 2026 nâng cấp lên biến tần Helios-K2 đạt hiệu suất chuyển đổi 97.2% và công suất định mức 25 kW.
Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả.

## 2. Quy định Đấu nối và Bảo trì
Đơn vị vận hành thực hiện kiểm định cách điện mỗi 12 tháng một lần nhờ cảm biến rò dòng liên tục tích hợp sẵn.
Biến tần Helios-K2 hỗ trợ cả giao thức Modbus TCP lẫn ngắt mạch khẩn cấp tự động trong 15 ms, tuy nhiên không tích hợp bộ phát Wi-Fi công cộng.
""",
    },
    {
        "doc_id": "v8_doc_maritime_port",
        "family": "maritime_port",
        "lang": "vi",
        "name": "Van_hanh_Cang_Thong_minh_Cai_Mep.md",
        "text": """# Hồ sơ Kỹ thuật Cảng Container Tự động Cái Mép

## 1. Thiết bị Bốc xếp Cầu tàu
Cầu tàu số 4 sử dụng hệ thống cẩu giàn tự hành mã hiệu Titan-C4 có sức nâng tối đa 65 tấn và tầm với 22 hàng container.
Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container.

## 2. Triển khai Tuyến Vận tải
Tuyến tàu trục Đông Á cập bến cố định tại Cầu tàu số 7 do đội điều độ Phương Đông phụ trách vận hành.
Kỹ sư trưởng phụ trách bảo trì cẩu Mariner-C7 là ông Trần Quốc Bảo, người từng thiết kế hệ thống chống lắc tại Cảng Hải Phòng năm 2019.
Hệ thống định vị cầu tàu dùng cảm biến LiDAR 3D chính xác 2 cm và không sử dụng vệ tinh thương mại trả phí để điều khiển tay gắp.
""",
    },
    {
        "doc_id": "v8_doc_biotech_lab",
        "family": "biotech_lab",
        "lang": "vi",
        "name": "Quy_trinh_Sinh_hoc_Phan_tu_Dong_Nam.md",
        "text": """# Quy trình Chuẩn Phòng Thí nghiệm Sinh học Phân tử Đông Nam

## 1. Bảo quản Mẫu và Thiết bị Khuếch đại
Mẫu RNA sau tách chiết phải được lưu trữ ngay trong tủ âm sâu CryoSafe-80 duy trì nhiệt độ ổn định -80 độ C.
Máy khuếch đại nhiệt BioCycle-96 hoàn tất 40 chu kỳ PCR trong 52 phút với sai số nhiệt độ tối đa 0.2 độ C.

## 2. An toàn Sinh học và Phân công
Trưởng nhóm xét nghiệm gen tại Phòng Đông Nam là Tiến sĩ Lê Hoàng Mai, trụ sở làm việc đặt tại Khu Công nghệ cao Thủ Đức.
Dung dịch đệm Lyse-B tương thích hoàn toàn với cột lọc silica nhưng không được trộn chung với chất tẩy rửa chứa hypochlorite vì sinh khí độc.
""",
    },
    {
        "doc_id": "v8_doc_rail_logistics",
        "family": "rail_logistics",
        "lang": "vi",
        "name": "Ky_thuat_Duong_sat_Toc_do_cao.md",
        "text": """# Đặc tả Kỹ thuật Tuyến Đường sắt Tốc độ cao Liên vùng

## 1. Thông số Đoàn tàu
Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn.
Đoàn tàu hàng nhanh mẫu Vận-Tải F2 đạt vận tốc khai thác tối đa 160 km/h với tải trọng trục 22.5 tấn.

## 2. Trung tâm Điều hành và Tín hiệu
Tuyến nhánh miền Trung ưu tiên vận hành đoàn tàu Sao-Việt S1 dưới sự kiểm soát của Trung tâm Điều độ Đà Nẵng.
Hệ thống tín hiệu sử dụng chuẩn ETCS cấp độ 3 truyền dữ liệu liên tục và không phụ thuộc đèn hiệu cơ khí ven đường ray.
Nhà cung cấp bộ hãm tái sinh cho mẫu Sao-Việt S1 là Tập đoàn Cơ khí Nam Á có nhà máy chính tại Đồng Nai.
""",
    },
    {
        "doc_id": "v8_doc_fintech_sla",
        "family": "fintech_sla",
        "lang": "vi",
        "name": "Chinh_sach_Thanh_toan_Ngan_hang_So.md",
        "text": """# Thỏa thuận Mức Dịch vụ Thanh toán Ngân hàng Số FinCore

## 1. Hạn mức Giao dịch và Thời gian Xử lý
Tài khoản định danh mức 2 có hạn mức chuyển khoản tối đa 500 triệu đồng mỗi ngày và thời gian quyết toán liên ngân hàng dưới 1.5 giây.
Tài khoản doanh nghiệp tiêu chuẩn có hạn mức chuyển khoản tối đa 5 tỷ đồng mỗi ngày với phí xác thực chữ ký số 0 đồng.

## 2. Khôi phục Thảm họa và Quy tắc Rủi ro
Hệ thống thanh toán lõi cam kết mục tiêu điểm khôi phục dữ liệu RPO bằng 0 giây và mục tiêu thời gian khôi phục dịch vụ RTO tối đa 4 phút.
Cổng thanh toán FinCore bắt buộc xác thực sinh trắc học cho giao dịch trên 10 triệu đồng và không cho phép chuyển tiền quốc tế đối với tài khoản chưa xác minh hộ chiếu.
""",
    },
    {
        "doc_id": "v8_doc_agritech_drone",
        "family": "agritech_drone",
        "lang": "vi",
        "name": "He_thong_Drone_Nong_nghiep_DBSCL.md",
        "text": """# Tài liệu Vận hành Thiết bị Bay Nông nghiệp Đồng bằng Sông Cửu Long

## 1. Cấu hình Các Dòng Thiết bị Bay
Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc.
Dòng máy bay trinh sát Đồng-Bằng M10 mang camera đa phổ 24 MP, nặng 3.8 kg và bay liên tục 42 phút mỗi lần sạc.

## 2. Quy chuẩn Thực địa và Hợp tác xã
Hợp tác xã Nông nghiệp An Giang triển khai đội bay Lúa-Xanh A40 để phun chế phẩm vi sinh trên 450 hecta lúa vụ Đông Xuân.
Trạm bảo dưỡng khu vực của dòng Lúa-Xanh A40 đặt tại thành phố Cần Thơ do kỹ sư Võ Minh Khang phụ trách.
Thiết bị Lúa-Xanh A40 được phép hoạt động khi tốc độ gió dưới 8 m/s nhưng cấm cất cánh trong bán kính 5 km quanh sân bay dân dụng.
""",
    },
    {
        "doc_id": "v8_doc_cyber_soc",
        "family": "cyber_soc",
        "lang": "vi",
        "name": "Quy_trinh_Ung_cuu_Su_co_SOC.md",
        "text": """# Sổ tay Ứng cứu Sự cố An ninh Mạng Trung tâm SOC

## 1. Phân cấp Sự cố và Thời hạn Phản hồi
Sự cố mức Nghiêm trọng (P1) yêu cầu cô lập máy chủ bị xâm nhập trong vòng 15 phút và báo cáo ban lãnh đạo trong 30 phút.
Sự cố mức Cao (P2) yêu cầu hoàn tất phân tích nhật ký truy cập trong 2 giờ và vá lỗ hổng trong 24 giờ.

## 2. Công cụ Phân tích và Lưu vết
Trung tâm SOC sử dụng nền tảng SIEM nội bộ mã hiệu Sentinel-VN lưu trữ nhật ký thô tối thiểu 365 ngày theo quy định kiểm toán.
Trưởng ca trực ứng cứu khẩn cấp P1 là chuyên gia Đặng Vũ Hưng, tốt nghiệp Đại học Bách Khoa Hà Nội năm 2016.
Nền tảng Sentinel-VN hỗ trợ phân tích gói tin mạng ngoại tuyến 100% và không gửi mẫu mã độc lên máy chủ đám mây bên ngoài.
""",
    },
    {
        "doc_id": "v8_doc_en_quantum_cryo",
        "family": "quantum_cryo",
        "lang": "en",
        "name": "Quantum_Cryogenic_Hardware_Report.md",
        "text": """# Cryogenic Quantum Control Hardware Technical Report

## 1. Dilution Refrigerator & Processor Specs
Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds.
Control rack CryoPulse-M4 consumes 420 W of electrical power and drives up to 128 microwave readout channels simultaneously.

## 2. Laboratory Integration
The Alpine Photonics Institute installed QubitCore-72 inside its low-vibration underground bunker in Zurich.
Chief hardware architect Dr. Hannah Lindholm led the thermal shielding redesign for QubitCore-72 in 2024.
CryoPulse-M4 supports real-time FPGA syndrome decoding with 320 ns latency and does not require liquid nitrogen pre-cooling on the readout board.
""",
    },
    {
        "doc_id": "v8_doc_en_satellite_leo",
        "family": "satellite_leo",
        "lang": "en",
        "name": "LEO_Optical_Constellation_Spec.md",
        "text": """# Low-Earth Orbit Optical Constellation Engineering Specification

## 1. Orbital & Communication Parameters
Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg.
Its laser inter-satellite link sustains 100 Gbps optical throughput across 2,500 km separation distances.

## 2. Ground Segment & Mission Operations
Mission control for OrbitMesh-S3 is managed from the Nordic Telemetry Center located in Tromso, Norway.
Propulsion engineer Kenji Takahashi designed the krypton Hall-effect thruster mounted on OrbitMesh-S3.
OrbitMesh-S3 uses autonomous star trackers for attitude control and does not broadcast unencrypted telemetry downlinks.
""",
    },
    {
        "doc_id": "v8_doc_en_ev_battery_2024",
        "family": "ev_battery",
        "lang": "en",
        "name": "SolidState_EV_Battery_Rev_2024.md",
        "text": """# Solid-State EV Battery Engineering Revision 2024

## 1. Cell Energy & Charging Performance
The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes.
Bench durability testing of the 2024 VoltCell-S1 pack confirmed 1,200 full cycles before reaching 80% state of health.

## 2. Thermal Safety & Manufacturing
The sulfide solid electrolyte maintains mechanical stability up to 160 degrees C and eliminates flammable liquid carbonate solvents.
Production pilot line Pilot-A in Stuttgart manufactures VoltCell-S1 pouches at 45 MWh annual capacity.
""",
    },
    {
        "doc_id": "v8_doc_en_ev_battery_2026",
        "family": "ev_battery",
        "lang": "en",
        "name": "SolidState_EV_Battery_Rev_2026.md",
        "text": """# Solid-State EV Battery Engineering Revision 2026

## 1. Cell Energy & Charging Performance
The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes.
Durability validation of the 2026 VoltCell-S2 pack confirmed 2,100 full cycles before reaching 80% state of health.

## 2. Thermal Safety & Manufacturing
The oxide-composite separator operates safely up to 210 degrees C and does not require external pressurized stack clamps.
Commercial factory Giga-B in Munich manufactures VoltCell-S2 cells at 4.5 GWh annual capacity.
""",
    },
    {
        "doc_id": "v8_doc_en_compiler_ir",
        "family": "compiler_ir",
        "lang": "en",
        "name": "Embedded_Neural_Compiler_Benchmark.md",
        "text": """# Embedded Neural Compiler Runtime Benchmark

## 1. Compact Runtime Measurements
Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.
Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification.
Runtime Tundra-L occupies 31 MB of memory, runs inference in 26.8 ms, and reaches 77.9% accuracy on offline document classification.

## 2. Authorship & Deployment Constraints
The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin.
Kestrel-S accelerates INT8 matrix multiplication on ARM NEON and does not support dynamic control-flow graphs at compile time.
""",
    },
    {
        "doc_id": "v8_doc_en_ocean_rov",
        "family": "ocean_rov",
        "lang": "en",
        "name": "DeepSea_ROV_Fleet_Manual.md",
        "text": """# Deep-Sea Autonomous ROV Fleet Technical Manual

## 1. Vehicle Capabilities
Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar.
Submersible ReefScout-1500 is rated for a maximum operating depth of 1,500 meters and weighs 145 kg in air.

## 2. Research Vessel Assignments
Oceanographic vessel RV Horizon deploys Abyssal-6000 during hydrothermal vent expeditions along the Mariana Trench.
Chief marine roboticist Dr. Samuel Okafor leads RV Horizon's sensor calibration crew from the Scripps Pier facility in San Diego.
Abyssal-6000 transmits high-definition video through a fiber-optic tether and does not rely on acoustic modems for live video streaming.
""",
    },
    {
        "doc_id": "v8_doc_en_climate_treaty",
        "family": "climate_treaty",
        "lang": "en",
        "name": "Regional_Carbon_Grid_Protocol.md",
        "text": """# Regional Carbon Accounting & Grid Compliance Protocol

## 1. Emission Thresholds & Verification Cycles
Tier-1 industrial power plants must keep carbon intensity below 310 gCO2/kWh and complete independent audits every 12 months.
Tier-2 municipal heating utilities must keep carbon intensity below 420 gCO2/kWh and file quarterly fuel-mix disclosures.

## 2. Enforcement & Exemptions
Compliance verification is overseen by the Northern Energy Clearinghouse headquartered in Copenhagen.
Facilities utilizing certified green hydrogen receive a 25% carbon-credit bonus, whereas emergency hospital backup generators are exempt from Tier-1 emission penalties.
""",
    },
    {
        "doc_id": "v8_doc_uni_exchange",
        "family": "uni_exchange",
        "lang": "vi",
        "name": "Chuong_trinh_Trao_doi_Quoc_te_2025.md",
        "text": """# Hướng dẫn Chương trình Trao đổi Sinh viên Quốc tế 2025

## 1. Tiêu chuẩn Xét tuyển và Trợ cấp
Ứng viên chương trình trao đổi học kỳ tại Nhật Bản cần điểm tích lũy GPA tối thiểu 3.30/4.00 và chứng chỉ ngoại ngữ đạt trình độ B2 trở lên.
Sinh viên trúng tuyển nhận khoản trợ cấp sinh hoạt 18 triệu đồng mỗi tháng trong tối đa 5 tháng học tập.

## 2. Trường Đối tác và Điều kiện Ràng buộc
Trường đối tác tiếp nhận ngành Kỹ thuật Máy tính là Viện Công nghệ Osaka do Giáo sư Sato Hiroshi làm điều phối viên học thuật.
Hồ sơ phải nộp trước ngày 15 tháng 4 hàng năm; sinh viên đang trong diện cảnh báo học vụ không được đăng ký tham gia chương trình trao đổi.
""",
    },
]


def _it(
    qid: str,
    bucket: str,
    lang: str,
    query: str,
    gold_docs: List[str],
    req_facts: List[str],
    supp_sents: List[str],
    *,
    answer_type: str = "factoid",
    should_refuse: bool = False,
    binary_gold: str = "",
    dialogue_id: str = "",
    turn_index: int = 0,
    prior_turns: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    return {
        "id": qid,
        "bucket": bucket,
        "lang": lang,
        "query": query,
        "gold_doc_ids": gold_docs,
        "required_facts": req_facts,
        "supporting_sentences": supp_sents,
        "answer_type": answer_type,
        "should_refuse": should_refuse,
        "binary_gold": binary_gold,
        "dialogue_id": dialogue_id,
        "turn_index": turn_index,
        "prior_turns": prior_turns or [],
    }


def build_items() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    # =========================================================================
    # 1. PARAPHRASE_SEMANTIC (40q: 20 VI + 20 EN) — Low lexical overlap!
    # =========================================================================
    paraphrase_specs = [
        # 20 VI paraphrases
        ("V8_PR_01", "vi", "Công suất phát tối đa của thiết bị đổi nguồn bản 2024 là bao nhiêu?", ["v8_doc_solar_2024"], ["18 kW"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW."]),
        ("V8_PR_02", "vi", "Bộ lưu điện bản 2026 chịu được bao nhiêu vòng nạp xả trong suốt vòng đời?", ["v8_doc_solar_2026"], ["6,200"], ["Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả."]),
        ("V8_PR_03", "vi", "Phải mất bao lâu thiết bị bảo vệ của Helios-K2 mới cắt điện khi có sự cố?", ["v8_doc_solar_2026"], ["15 ms"], ["Biến tần Helios-K2 hỗ trợ cả giao thức Modbus TCP lẫn ngắt mạch khẩn cấp tự động trong 15 ms, tuy nhiên không tích hợp bộ phát Wi-Fi công cộng."]),
        ("V8_PR_04", "vi", "Khả năng nâng hàng nặng nhất của thiết bị cẩu đặt ở bến số 4 đạt mức nào?", ["v8_doc_maritime_port"], ["65 tấn"], ["Cầu tàu số 4 sử dụng hệ thống cẩu giàn tự hành mã hiệu Titan-C4 có sức nâng tối đa 65 tấn và tầm với 22 hàng container."]),
        ("V8_PR_05", "vi", "Độ sai lệch định vị của cảm biến quét laser trên bến cảng là bao nhiêu?", ["v8_doc_maritime_port"], ["2 cm"], ["Hệ thống định vị cầu tàu dùng cảm biến LiDAR 3D chính xác 2 cm và không sử dụng vệ tinh thương mại trả phí để điều khiển tay gắp."]),
        ("V8_PR_06", "vi", "Vật liệu di truyền RNA sau khi chiết tách cần giữ lạnh ở mức nhiệt nào?", ["v8_doc_biotech_lab"], ["-80 độ C"], ["Mẫu RNA sau tách chiết phải được lưu trữ ngay trong tủ âm sâu CryoSafe-80 duy trì nhiệt độ ổn định -80 độ C."]),
        ("V8_PR_07", "vi", "Một mẻ chạy 40 vòng nhân bản DNA trên BioCycle-96 tiêu tốn bao nhiêu thời gian?", ["v8_doc_biotech_lab"], ["52 phút"], ["Máy khuếch đại nhiệt BioCycle-96 hoàn tất 40 chu kỳ PCR trong 52 phút với sai số nhiệt độ tối đa 0.2 độ C."]),
        ("V8_PR_08", "vi", "Tốc độ chạy nhanh nhất của tàu chở khách Sao-Việt S1 là bao nhiêu?", ["v8_doc_rail_logistics"], ["320 km/h"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."]),
        ("V8_PR_09", "vi", "Áp lực tối đa trên mỗi trục bánh của tàu chở hàng Vận-Tải F2 bằng bao nhiêu?", ["v8_doc_rail_logistics"], ["22.5 tấn"], ["Đoàn tàu hàng nhanh mẫu Vận-Tải F2 đạt vận tốc khai thác tối đa 160 km/h với tải trọng trục 22.5 tấn."]),
        ("V8_PR_10", "vi", "Khách hàng cá nhân xác thực cấp 2 được chuyển tối đa bao nhiêu tiền trong một ngày?", ["v8_doc_fintech_sla"], ["500 triệu đồng"], ["Tài khoản định danh mức 2 có hạn mức chuyển khoản tối đa 500 triệu đồng mỗi ngày và thời gian quyết toán liên ngân hàng dưới 1.5 giây."]),
        ("V8_PR_11", "vi", "Mức mất mát dữ liệu tối đa cho phép khi hệ thống FinCore gặp sự cố thảm họa là bao nhiêu?", ["v8_doc_fintech_sla"], ["0 giây"], ["Hệ thống thanh toán lõi cam kết mục tiêu điểm khôi phục dữ liệu RPO bằng 0 giây và mục tiêu thời gian khôi phục dịch vụ RTO tối đa 4 phút."]),
        ("V8_PR_12", "vi", "Khoản tiền chuyển từ mức nào trở lên thì FinCore đòi quét khuôn mặt hoặc vân tay?", ["v8_doc_fintech_sla"], ["10 triệu đồng"], ["Cổng thanh toán FinCore bắt buộc xác thực sinh trắc học cho giao dịch trên 10 triệu đồng và không cho phép chuyển tiền quốc tế đối với tài khoản chưa xác minh hộ chiếu."]),
        ("V8_PR_13", "vi", "Mỗi pin sạc đầy giúp máy bay khảo sát Đồng-Bằng M10 lơ lửng trên không được bao lâu?", ["v8_doc_agritech_drone"], ["42 phút"], ["Dòng máy bay trinh sát Đồng-Bằng M10 mang camera đa phổ 24 MP, nặng 3.8 kg và bay liên tục 42 phút mỗi lần sạc."]),
        ("V8_PR_14", "vi", "Bình chứa dung dịch trên máy bay phun Lúa-Xanh A40 chở được khối lượng bao nhiêu?", ["v8_doc_agritech_drone"], ["40 kg"], ["Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc."]),
        ("V8_PR_15", "vi", "Điều kiện gió lớn nhất cho phép cất cánh Lúa-Xanh A40 là bao nhiêu?", ["v8_doc_agritech_drone"], ["8 m/s"], ["Thiết bị Lúa-Xanh A40 được phép hoạt động khi tốc độ gió dưới 8 m/s nhưng cấm cất cánh trong bán kính 5 km quanh sân bay dân dụng."]),
        ("V8_PR_16", "vi", "Khi phát hiện tấn công mạng khẩn cấp P1, đội trực có bao nhiêu phút để ngắt kết nối máy bị nhiễm?", ["v8_doc_cyber_soc"], ["15 phút"], ["Sự cố mức Nghiêm trọng (P1) yêu cầu cô lập máy chủ bị xâm nhập trong vòng 15 phút và báo cáo ban lãnh đạo trong 30 phút."]),
        ("V8_PR_17", "vi", "Dữ liệu log thô trong Sentinel-VN bắt buộc giữ lại ít nhất bao lâu để phục vụ hậu kiểm?", ["v8_doc_cyber_soc"], ["365 ngày"], ["Trung tâm SOC sử dụng nền tảng SIEM nội bộ mã hiệu Sentinel-VN lưu trữ nhật ký thô tối thiểu 365 ngày theo quy định kiểm toán."]),
        ("V8_PR_18", "vi", "Hạn chót hàng năm để gửi đơn xin đi học trao đổi tại Nhật là ngày nào?", ["v8_doc_uni_exchange"], ["15 tháng 4"], ["Hồ sơ phải nộp trước ngày 15 tháng 4 hàng năm; sinh viên đang trong diện cảnh báo học vụ không được đăng ký tham gia chương trình trao đổi."]),
        ("V8_PR_19", "vi", "Mỗi tháng sinh viên đi trao đổi Nhật Bản được hỗ trợ chi phí ăn ở bao nhiêu tiền?", ["v8_doc_uni_exchange"], ["18 triệu đồng"], ["Sinh viên trúng tuyển nhận khoản trợ cấp sinh hoạt 18 triệu đồng mỗi tháng trong tối đa 5 tháng học tập."]),
        ("V8_PR_20", "vi", "Chu kỳ kiểm tra an toàn cách điện của lưới mặt trời bản 2024 kéo dài bao lâu?", ["v8_doc_solar_2024"], ["6 tháng"], ["Đơn vị vận hành bắt buộc thực hiện kiểm định cách điện mỗi 6 tháng một lần và lưu nhật ký đo đạc nội bộ."]),
        # 20 EN paraphrases
        ("V8_PR_21", "en", "How cold is the lowest stage where QubitCore-72 runs?", ["v8_doc_en_quantum_cryo"], ["12 mK"], ["Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds."]),
        ("V8_PR_22", "en", "How much electricity does the CryoPulse-M4 electronics cabinet draw?", ["v8_doc_en_quantum_cryo"], ["420 W"], ["Control rack CryoPulse-M4 consumes 420 W of electrical power and drives up to 128 microwave readout channels simultaneously."]),
        ("V8_PR_23", "en", "What is the delay of FPGA error-syndrome decoding on CryoPulse-M4?", ["v8_doc_en_quantum_cryo"], ["320 ns"], ["CryoPulse-M4 supports real-time FPGA syndrome decoding with 320 ns latency and does not require liquid nitrogen pre-cooling on the readout board."]),
        ("V8_PR_24", "en", "How high above Earth does the OrbitMesh-S3 satellite circle?", ["v8_doc_en_satellite_leo"], ["540 km"], ["Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."]),
        ("V8_PR_25", "en", "What data bandwidth can the laser link between OrbitMesh-S3 spacecraft maintain?", ["v8_doc_en_satellite_leo"], ["100 Gbps"], ["Its laser inter-satellite link sustains 100 Gbps optical throughput across 2,500 km separation distances."]),
        ("V8_PR_26", "en", "How heavy is an OrbitMesh-S3 satellite fueled for liftoff?", ["v8_doc_en_satellite_leo"], ["285 kg"], ["Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."]),
        ("V8_PR_27", "en", "How fast does the 2024 solid-state EV cell replenish from 10% to 80%?", ["v8_doc_en_ev_battery_2024"], ["18 minutes"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes."]),
        ("V8_PR_28", "en", "What annual output can the Stuttgart pilot plant build for VoltCell-S1?", ["v8_doc_en_ev_battery_2024"], ["45 MWh"], ["Production pilot line Pilot-A in Stuttgart manufactures VoltCell-S1 pouches at 45 MWh annual capacity."]),
        ("V8_PR_29", "en", "What maximum heat can the 2026 VoltCell-S2 separator withstand safely?", ["v8_doc_en_ev_battery_2026"], ["210 degrees C"], ["The oxide-composite separator operates safely up to 210 degrees C and does not require external pressurized stack clamps."]),
        ("V8_PR_30", "en", "How many charge-discharge lifecycles did the 2026 VoltCell-S2 battery pass?", ["v8_doc_en_ev_battery_2026"], ["2,100"], ["Durability validation of the 2026 VoltCell-S2 pack confirmed 2,100 full cycles before reaching 80% state of health."]),
        ("V8_PR_31", "en", "How much RAM footprint does the Zephyr-Q runtime consume?", ["v8_doc_en_compiler_ir"], ["42 MB"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification."]),
        ("V8_PR_32", "en", "How long does a single inference pass take on Kestrel-S?", ["v8_doc_en_compiler_ir"], ["9.2 ms"], ["Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification."]),
        ("V8_PR_33", "en", "What classification score does Tundra-L obtain offline?", ["v8_doc_en_compiler_ir"], ["77.9%"], ["Runtime Tundra-L occupies 31 MB of memory, runs inference in 26.8 ms, and reaches 77.9% accuracy on offline document classification."]),
        ("V8_PR_34", "en", "How far underwater can the Abyssal-6000 robotic vehicle dive?", ["v8_doc_en_ocean_rov"], ["6,000 meters"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
        ("V8_PR_35", "en", "What acoustic frequency does the seabed mapping sonar on Abyssal-6000 emit?", ["v8_doc_en_ocean_rov"], ["400 kHz"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
        ("V8_PR_36", "en", "What is the dry weight of the ReefScout-1500 submersible?", ["v8_doc_en_ocean_rov"], ["145 kg"], ["Submersible ReefScout-1500 is rated for a maximum operating depth of 1,500 meters and weighs 145 kg in air."]),
        ("V8_PR_37", "en", "What carbon cap must Tier-1 industrial power plants stay under?", ["v8_doc_en_climate_treaty"], ["310 gCO2/kWh"], ["Tier-1 industrial power plants must keep carbon intensity below 310 gCO2/kWh and complete independent audits every 12 months."]),
        ("V8_PR_38", "en", "What extra carbon-credit reward is granted to sites running verified green hydrogen?", ["v8_doc_en_climate_treaty"], ["25%"], ["Facilities utilizing certified green hydrogen receive a 25% carbon-credit bonus, whereas emergency hospital backup generators are exempt from Tier-1 emission penalties."]),
        ("V8_PR_39", "en", "Which city houses the agency supervising carbon protocol compliance?", ["v8_doc_en_climate_treaty"], ["Copenhagen"], ["Compliance verification is overseen by the Northern Energy Clearinghouse headquartered in Copenhagen."]),
        ("V8_PR_40", "en", "How often must Tier-1 power plants undergo external compliance checks?", ["v8_doc_en_climate_treaty"], ["12 months"], ["Tier-1 industrial power plants must keep carbon intensity below 310 gCO2/kWh and complete independent audits every 12 months."]),
    ]
    for qid, lang, q, docs, facts, sents in paraphrase_specs:
        items.append(_it(qid, "paraphrase_semantic", lang, q, docs, facts, sents, answer_type="factoid"))

    # =========================================================================
    # 2. MULTIHOP_BRIDGE (40q: 20 VI + 20 EN) — True 2-hop & 3-hop chains!
    # =========================================================================
    multihop_specs = [
        # 20 VI multi-hop
        ("V8_MH_01", "vi", "Cẩu giàn tại cầu tàu mà tuyến tàu trục Đông Á cập bến có sức nâng tối đa bao nhiêu tấn?", ["v8_doc_maritime_port"], ["80 tấn"], ["Tuyến tàu trục Đông Á cập bến cố định tại Cầu tàu số 7 do đội điều độ Phương Đông phụ trách vận hành.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
        ("V8_MH_02", "vi", "Ai là kỹ sư trưởng bảo trì cẩu giàn đang lắp tại bến cố định của tuyến tàu trục Đông Á?", ["v8_doc_maritime_port"], ["Trần Quốc Bảo"], ["Tuyến tàu trục Đông Á cập bến cố định tại Cầu tàu số 7 do đội điều độ Phương Đông phụ trách vận hành.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container.", "Kỹ sư trưởng phụ trách bảo trì cẩu Mariner-C7 là ông Trần Quốc Bảo, người từng thiết kế hệ thống chống lắc tại Cảng Hải Phòng năm 2019."]),
        ("V8_MH_03", "vi", "Cẩu giàn do kỹ sư Trần Quốc Bảo bảo trì có tầm với bao nhiêu hàng container?", ["v8_doc_maritime_port"], ["24 hàng container"], ["Kỹ sư trưởng phụ trách bảo trì cẩu Mariner-C7 là ông Trần Quốc Bảo, người từng thiết kế hệ thống chống lắc tại Cảng Hải Phòng năm 2019.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
        ("V8_MH_04", "vi", "Tuyến tàu trục Đông Á cập bến tại cầu tàu sử dụng cẩu có mã hiệu gì?", ["v8_doc_maritime_port"], ["Mariner-C7"], ["Tuyến tàu trục Đông Á cập bến cố định tại Cầu tàu số 7 do đội điều độ Phương Đông phụ trách vận hành.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
        ("V8_MH_05", "vi", "Đoàn tàu được ưu tiên chạy trên tuyến nhánh miền Trung đạt vận tốc khai thác tối đa bao nhiêu km/h?", ["v8_doc_rail_logistics"], ["320 km/h"], ["Tuyến nhánh miền Trung ưu tiên vận hành đoàn tàu Sao-Việt S1 dưới sự kiểm soát của Trung tâm Điều độ Đà Nẵng.", "Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."]),
        ("V8_MH_06", "vi", "Nhà máy chính của tập đoàn cung cấp bộ hãm tái sinh cho đoàn tàu chạy tuyến nhánh miền Trung nằm ở tỉnh nào?", ["v8_doc_rail_logistics"], ["Đồng Nai"], ["Tuyến nhánh miền Trung ưu tiên vận hành đoàn tàu Sao-Việt S1 dưới sự kiểm soát của Trung tâm Điều độ Đà Nẵng.", "Nhà cung cấp bộ hãm tái sinh cho mẫu Sao-Việt S1 là Tập đoàn Cơ khí Nam Á có nhà máy chính tại Đồng Nai."]),
        ("V8_MH_07", "vi", "Đoàn tàu sử dụng bộ hãm tái sinh do Tập đoàn Cơ khí Nam Á cung cấp có tải trọng trục bao nhiêu tấn?", ["v8_doc_rail_logistics"], ["17 tấn"], ["Nhà cung cấp bộ hãm tái sinh cho mẫu Sao-Việt S1 là Tập đoàn Cơ khí Nam Á có nhà máy chính tại Đồng Nai.", "Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."]),
        ("V8_MH_08", "vi", "Trung tâm điều độ nào kiểm soát mẫu tàu có vận tốc khai thác cao hơn giữa Sao-Việt S1 và Vận-Tải F2?", ["v8_doc_rail_logistics"], ["Đà Nẵng"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn.", "Tuyến nhánh miền Trung ưu tiên vận hành đoàn tàu Sao-Việt S1 dưới sự kiểm soát của Trung tâm Điều độ Đà Nẵng."]),
        ("V8_MH_09", "vi", "Thiết bị bay mà Hợp tác xã Nông nghiệp An Giang triển khai bay liên tục được bao nhiêu phút mỗi lần sạc?", ["v8_doc_agritech_drone"], ["14 phút"], ["Hợp tác xã Nông nghiệp An Giang triển khai đội bay Lúa-Xanh A40 để phun chế phẩm vi sinh trên 450 hecta lúa vụ Đông Xuân.", "Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc."]),
        ("V8_MH_10", "vi", "Trạm bảo dưỡng của dòng máy bay đang phun vi sinh tại Hợp tác xã An Giang đặt ở thành phố nào?", ["v8_doc_agritech_drone"], ["Cần Thơ"], ["Hợp tác xã Nông nghiệp An Giang triển khai đội bay Lúa-Xanh A40 để phun chế phẩm vi sinh trên 450 hecta lúa vụ Đông Xuân.", "Trạm bảo dưỡng khu vực của dòng Lúa-Xanh A40 đặt tại thành phố Cần Thơ do kỹ sư Võ Minh Khang phụ trách."]),
        ("V8_MH_11", "vi", "Ai phụ trách trạm bảo dưỡng cho dòng máy bay mang bình phun 40 kg?", ["v8_doc_agritech_drone"], ["Võ Minh Khang"], ["Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc.", "Trạm bảo dưỡng khu vực của dòng Lúa-Xanh A40 đặt tại thành phố Cần Thơ do kỹ sư Võ Minh Khang phụ trách."]),
        ("V8_MH_12", "vi", "Dòng drone do trạm kỹ sư Võ Minh Khang bảo dưỡng được phép hoạt động khi tốc độ gió tối đa bao nhiêu?", ["v8_doc_agritech_drone"], ["8 m/s"], ["Trạm bảo dưỡng khu vực của dòng Lúa-Xanh A40 đặt tại thành phố Cần Thơ do kỹ sư Võ Minh Khang phụ trách.", "Thiết bị Lúa-Xanh A40 được phép hoạt động khi tốc độ gió dưới 8 m/s nhưng cấm cất cánh trong bán kính 5 km quanh sân bay dân dụng."]),
        ("V8_MH_13", "vi", "Trưởng ca trực phụ trách mức sự cố yêu cầu cô lập máy chủ trong 15 phút tốt nghiệp đại học nào?", ["v8_doc_cyber_soc"], ["Đại học Bách Khoa Hà Nội"], ["Sự cố mức Nghiêm trọng (P1) yêu cầu cô lập máy chủ bị xâm nhập trong vòng 15 phút và báo cáo ban lãnh đạo trong 30 phút.", "Trưởng ca trực ứng cứu khẩn cấp P1 là chuyên gia Đặng Vũ Hưng, tốt nghiệp Đại học Bách Khoa Hà Nội năm 2016."]),
        ("V8_MH_14", "vi", "Chuyên gia Đặng Vũ Hưng phụ trách mức sự cố yêu cầu báo cáo ban lãnh đạo trong vòng bao nhiêu phút?", ["v8_doc_cyber_soc"], ["30 phút"], ["Trưởng ca trực ứng cứu khẩn cấp P1 là chuyên gia Đặng Vũ Hưng, tốt nghiệp Đại học Bách Khoa Hà Nội năm 2016.", "Sự cố mức Nghiêm trọng (P1) yêu cầu cô lập máy chủ bị xâm nhập trong vòng 15 phút và báo cáo ban lãnh đạo trong 30 phút."]),
        ("V8_MH_15", "vi", "Trụ sở làm việc của trưởng nhóm xét nghiệm gen tại cơ sở dùng máy BioCycle-96 đặt ở đâu?", ["v8_doc_biotech_lab"], ["Thủ Đức"], ["Máy khuếch đại nhiệt BioCycle-96 hoàn tất 40 chu kỳ PCR trong 52 phút với sai số nhiệt độ tối đa 0.2 độ C.", "Trưởng nhóm xét nghiệm gen tại Phòng Đông Nam là Tiến sĩ Lê Hoàng Mai, trụ sở làm việc đặt tại Khu Công nghệ cao Thủ Đức."]),
        ("V8_MH_16", "vi", "Biến tần có hiệu suất 97.2% có thời gian ngắt mạch khẩn cấp bao nhiêu ms?", ["v8_doc_solar_2026"], ["15 ms"], ["Hệ thống lưới điện siêu nhỏ bản 2026 nâng cấp lên biến tần Helios-K2 đạt hiệu suất chuyển đổi 97.2% và công suất định mức 25 kW.", "Biến tần Helios-K2 hỗ trợ cả giao thức Modbus TCP lẫn ngắt mạch khẩn cấp tự động trong 15 ms, tuy nhiên không tích hợp bộ phát Wi-Fi công cộng."]),
        ("V8_MH_17", "vi", "Phiên bản lưới điện mặt trời dùng biến tần Helios-K2 có cụm pin dung lượng khả dụng bao nhiêu kWh?", ["v8_doc_solar_2026"], ["90 kWh"], ["Hệ thống lưới điện siêu nhỏ bản 2026 nâng cấp lên biến tần Helios-K2 đạt hiệu suất chuyển đổi 97.2% và công suất định mức 25 kW.", "Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả."]),
        ("V8_MH_18", "vi", "Phiên bản lưới mặt trời trang bị biến tần công suất 18 kW có chu kỳ kiểm định cách điện bao lâu một lần?", ["v8_doc_solar_2024"], ["6 tháng"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW.", "Đơn vị vận hành bắt buộc thực hiện kiểm định cách điện mỗi 6 tháng một lần và lưu nhật ký đo đạc nội bộ."]),
        ("V8_MH_19", "vi", "Cầu tàu có đội điều độ Phương Đông vận hành nằm ở số mấy và cẩu tại đó có tầm với bao nhiêu hàng?", ["v8_doc_maritime_port"], ["số 7", "24 hàng container"], ["Tuyến tàu trục Đông Á cập bến cố định tại Cầu tàu số 7 do đội điều độ Phương Đông phụ trách vận hành.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
        ("V8_MH_20", "vi", "Điều phối viên học thuật tại trường đối tác Nhật Bản của chương trình trợ cấp 18 triệu đồng mỗi tháng là ai?", ["v8_doc_uni_exchange"], ["Sato Hiroshi"], ["Sinh viên trúng tuyển nhận khoản trợ cấp sinh hoạt 18 triệu đồng mỗi tháng trong tối đa 5 tháng học tập.", "Trường đối tác tiếp nhận ngành Kỹ thuật Máy tính là Viện Công nghệ Osaka do Giáo sư Sato Hiroshi làm điều phối viên học thuật."]),
        # 20 EN multi-hop
        ("V8_MH_21", "en", "In which city is the quantum processor designed by Dr. Hannah Lindholm installed?", ["v8_doc_en_quantum_cryo"], ["Zurich"], ["Chief hardware architect Dr. Hannah Lindholm led the thermal shielding redesign for QubitCore-72 in 2024.", "The Alpine Photonics Institute installed QubitCore-72 inside its low-vibration underground bunker in Zurich."]),
        ("V8_MH_22", "en", "What median coherence time does the quantum processor installed at Alpine Photonics Institute achieve?", ["v8_doc_en_quantum_cryo"], ["185 microseconds"], ["The Alpine Photonics Institute installed QubitCore-72 inside its low-vibration underground bunker in Zurich.", "Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds."]),
        ("V8_MH_23", "en", "At what base temperature does the processor redesigned by Dr. Hannah Lindholm operate?", ["v8_doc_en_quantum_cryo"], ["12 mK"], ["Chief hardware architect Dr. Hannah Lindholm led the thermal shielding redesign for QubitCore-72 in 2024.", "Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds."]),
        ("V8_MH_24", "en", "Where is the mission control center for the spacecraft equipped with Kenji Takahashi's thruster?", ["v8_doc_en_satellite_leo"], ["Tromso", "Norway"], ["Propulsion engineer Kenji Takahashi designed the krypton Hall-effect thruster mounted on OrbitMesh-S3.", "Mission control for OrbitMesh-S3 is managed from the Nordic Telemetry Center located in Tromso, Norway."]),
        ("V8_MH_25", "en", "What orbital altitude does the satellite managed from the Nordic Telemetry Center fly at?", ["v8_doc_en_satellite_leo"], ["540 km"], ["Mission control for OrbitMesh-S3 is managed from the Nordic Telemetry Center located in Tromso, Norway.", "Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."]),
        ("V8_MH_26", "en", "What is the wet launch mass of the spacecraft using Kenji Takahashi's propulsion design?", ["v8_doc_en_satellite_leo"], ["285 kg"], ["Propulsion engineer Kenji Takahashi designed the krypton Hall-effect thruster mounted on OrbitMesh-S3.", "Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."]),
        ("V8_MH_27", "en", "In which city is the research group led by the author of the highest-accuracy runtime located?", ["v8_doc_en_compiler_ir"], ["Austin"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin."]),
        ("V8_MH_28", "en", "Who authored the embedded compiler runtime that occupies 42 MB of memory?", ["v8_doc_en_compiler_ir"], ["Clara Mendoza"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin."]),
        ("V8_MH_29", "en", "What inference latency does the runtime authored by Dr. Clara Mendoza achieve?", ["v8_doc_en_compiler_ir"], ["14.5 ms"], ["The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin.", "Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification."]),
        ("V8_MH_30", "en", "What accuracy does the runtime directed from Austin achieve on offline document classification?", ["v8_doc_en_compiler_ir"], ["84.6%"], ["The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin.", "Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification."]),
        ("V8_MH_31", "en", "What is the maximum operating depth of the submersible deployed by oceanographic vessel RV Horizon?", ["v8_doc_en_ocean_rov"], ["6,000 meters"], ["Oceanographic vessel RV Horizon deploys Abyssal-6000 during hydrothermal vent expeditions along the Mariana Trench.", "Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
        ("V8_MH_32", "en", "Where is the sensor calibration crew based for the vessel that deploys Abyssal-6000?", ["v8_doc_en_ocean_rov"], ["San Diego"], ["Oceanographic vessel RV Horizon deploys Abyssal-6000 during hydrothermal vent expeditions along the Mariana Trench.", "Chief marine roboticist Dr. Samuel Okafor leads RV Horizon's sensor calibration crew from the Scripps Pier facility in San Diego."]),
        ("V8_MH_33", "en", "What sonar frequency is carried by the submersible deployed by Dr. Samuel Okafor's vessel?", ["v8_doc_en_ocean_rov"], ["400 kHz"], ["Chief marine roboticist Dr. Samuel Okafor leads RV Horizon's sensor calibration crew from the Scripps Pier facility in San Diego.", "Oceanographic vessel RV Horizon deploys Abyssal-6000 during hydrothermal vent expeditions along the Mariana Trench.", "Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
        ("V8_MH_34", "en", "In which city is the factory producing the EV battery cell that charges in 11 minutes?", ["v8_doc_en_ev_battery_2026"], ["Munich"], ["The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes.", "Commercial factory Giga-B in Munich manufactures VoltCell-S2 cells at 4.5 GWh annual capacity."]),
        ("V8_MH_35", "en", "What is the annual manufacturing capacity of the plant producing the 380 Wh/kg EV cell?", ["v8_doc_en_ev_battery_2024"], ["45 MWh"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes.", "Production pilot line Pilot-A in Stuttgart manufactures VoltCell-S1 pouches at 45 MWh annual capacity."]),
        ("V8_MH_36", "en", "What energy density does the battery cell manufactured at Giga-B in Munich reach?", ["v8_doc_en_ev_battery_2026"], ["465 Wh/kg"], ["Commercial factory Giga-B in Munich manufactures VoltCell-S2 cells at 4.5 GWh annual capacity.", "The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes."]),
        ("V8_MH_37", "en", "How many full cycles did the battery cell produced in Stuttgart survive during durability testing?", ["v8_doc_en_ev_battery_2024"], ["1,200"], ["Production pilot line Pilot-A in Stuttgart manufactures VoltCell-S1 pouches at 45 MWh annual capacity.", "Bench durability testing of the 2024 VoltCell-S1 pack confirmed 1,200 full cycles before reaching 80% state of health."]),
        ("V8_MH_38", "en", "Between VoltCell-S1 and VoltCell-S2, which city manufactures the cell with higher cycle life?", ["v8_doc_en_ev_battery_2024", "v8_doc_en_ev_battery_2026"], ["Munich"], ["Bench durability testing of the 2024 VoltCell-S1 pack confirmed 1,200 full cycles before reaching 80% state of health.", "Durability validation of the 2026 VoltCell-S2 pack confirmed 2,100 full cycles before reaching 80% state of health.", "Commercial factory Giga-B in Munich manufactures VoltCell-S2 cells at 4.5 GWh annual capacity."]),
        ("V8_MH_39", "en", "What is the annual capacity of the factory producing the battery cell with higher energy density between 2024 and 2026?", ["v8_doc_en_ev_battery_2024", "v8_doc_en_ev_battery_2026"], ["4.5 GWh"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes.", "The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes.", "Commercial factory Giga-B in Munich manufactures VoltCell-S2 cells at 4.5 GWh annual capacity."]),
        ("V8_MH_40", "en", "Which facility group in San Diego supports the ROV that dives along the Mariana Trench?", ["v8_doc_en_ocean_rov"], ["Scripps Pier", "Samuel Okafor"], ["Oceanographic vessel RV Horizon deploys Abyssal-6000 during hydrothermal vent expeditions along the Mariana Trench.", "Chief marine roboticist Dr. Samuel Okafor leads RV Horizon's sensor calibration crew from the Scripps Pier facility in San Diego."]),
    ]
    for qid, lang, q, docs, facts, sents in multihop_specs:
        items.append(_it(qid, "multihop_bridge", lang, q, docs, facts, sents, answer_type="multihop"))

    # =========================================================================
    # 3. ATOMIC_CLAUSE_NLI (40q: 20 VI + 20 EN) — Mixed positive+negative clauses!
    # =========================================================================
    nli_specs = [
        # 20 VI binary (paired affirmative & negative on SAME mixed-clause sentences!)
        ("V8_NLI_01", "vi", "Biến tần Helios-K1 có hỗ trợ giám sát qua giao thức Modbus RTU không?", ["v8_doc_solar_2024"], ["Modbus RTU"], ["Biến tần Helios-K1 hỗ trợ giám sát qua giao thức Modbus RTU và không hỗ trợ cập nhật phần mềm tự động từ xa qua Internet."], "yes"),
        ("V8_NLI_02", "vi", "Biến tần Helios-K1 có hỗ trợ cập nhật phần mềm tự động từ xa qua Internet không?", ["v8_doc_solar_2024"], ["không hỗ trợ"], ["Biến tần Helios-K1 hỗ trợ giám sát qua giao thức Modbus RTU và không hỗ trợ cập nhật phần mềm tự động từ xa qua Internet."], "no"),
        ("V8_NLI_03", "vi", "Biến tần Helios-K2 có hỗ trợ giao thức Modbus TCP không?", ["v8_doc_solar_2026"], ["Modbus TCP"], ["Biến tần Helios-K2 hỗ trợ cả giao thức Modbus TCP lẫn ngắt mạch khẩn cấp tự động trong 15 ms, tuy nhiên không tích hợp bộ phát Wi-Fi công cộng."], "yes"),
        ("V8_NLI_04", "vi", "Biến tần Helios-K2 có tích hợp bộ phát Wi-Fi công cộng không?", ["v8_doc_solar_2026"], ["không tích hợp"], ["Biến tần Helios-K2 hỗ trợ cả giao thức Modbus TCP lẫn ngắt mạch khẩn cấp tự động trong 15 ms, tuy nhiên không tích hợp bộ phát Wi-Fi công cộng."], "no"),
        ("V8_NLI_05", "vi", "Hệ thống định vị cầu tàu Cái Mép có dùng cảm biến LiDAR 3D không?", ["v8_doc_maritime_port"], ["LiDAR 3D"], ["Hệ thống định vị cầu tàu dùng cảm biến LiDAR 3D chính xác 2 cm và không sử dụng vệ tinh thương mại trả phí để điều khiển tay gắp."], "yes"),
        ("V8_NLI_06", "vi", "Hệ thống định vị cầu tàu Cái Mép có sử dụng vệ tinh thương mại trả phí để điều khiển tay gắp không?", ["v8_doc_maritime_port"], ["không sử dụng"], ["Hệ thống định vị cầu tàu dùng cảm biến LiDAR 3D chính xác 2 cm và không sử dụng vệ tinh thương mại trả phí để điều khiển tay gắp."], "no"),
        ("V8_NLI_07", "vi", "Dung dịch đệm Lyse-B có tương thích với cột lọc silica không?", ["v8_doc_biotech_lab"], ["silica"], ["Dung dịch đệm Lyse-B tương thích hoàn toàn với cột lọc silica nhưng không được trộn chung với chất tẩy rửa chứa hypochlorite vì sinh khí độc."], "yes"),
        ("V8_NLI_08", "vi", "Dung dịch đệm Lyse-B có được trộn chung với chất tẩy rửa chứa hypochlorite không?", ["v8_doc_biotech_lab"], ["không được trộn"], ["Dung dịch đệm Lyse-B tương thích hoàn toàn với cột lọc silica nhưng không được trộn chung với chất tẩy rửa chứa hypochlorite vì sinh khí độc."], "no"),
        ("V8_NLI_09", "vi", "Hệ thống tín hiệu đường sắt có dùng chuẩn ETCS cấp độ 3 không?", ["v8_doc_rail_logistics"], ["ETCS cấp độ 3"], ["Hệ thống tín hiệu sử dụng chuẩn ETCS cấp độ 3 truyền dữ liệu liên tục và không phụ thuộc đèn hiệu cơ khí ven đường ray."], "yes"),
        ("V8_NLI_10", "vi", "Hệ thống tín hiệu đường sắt có phụ thuộc đèn hiệu cơ khí ven đường ray không?", ["v8_doc_rail_logistics"], ["không phụ thuộc"], ["Hệ thống tín hiệu sử dụng chuẩn ETCS cấp độ 3 truyền dữ liệu liên tục và không phụ thuộc đèn hiệu cơ khí ven đường ray."], "no"),
        ("V8_NLI_11", "vi", "Cổng thanh toán FinCore có bắt buộc xác thực sinh trắc học cho giao dịch trên 10 triệu đồng không?", ["v8_doc_fintech_sla"], ["sinh trắc học"], ["Cổng thanh toán FinCore bắt buộc xác thực sinh trắc học cho giao dịch trên 10 triệu đồng và không cho phép chuyển tiền quốc tế đối với tài khoản chưa xác minh hộ chiếu."], "yes"),
        ("V8_NLI_12", "vi", "Tài khoản chưa xác minh hộ chiếu có được phép chuyển tiền quốc tế trên FinCore không?", ["v8_doc_fintech_sla"], ["không cho phép"], ["Cổng thanh toán FinCore bắt buộc xác thực sinh trắc học cho giao dịch trên 10 triệu đồng và không cho phép chuyển tiền quốc tế đối với tài khoản chưa xác minh hộ chiếu."], "no"),
        ("V8_NLI_13", "vi", "Thiết bị Lúa-Xanh A40 có được phép cất cánh trong bán kính 5 km quanh sân bay dân dụng không?", ["v8_doc_agritech_drone"], ["cấm cất cánh"], ["Thiết bị Lúa-Xanh A40 được phép hoạt động khi tốc độ gió dưới 8 m/s nhưng cấm cất cánh trong bán kính 5 km quanh sân bay dân dụng."], "no"),
        ("V8_NLI_14", "vi", "Thiết bị Lúa-Xanh A40 có được phép hoạt động khi tốc độ gió dưới 8 m/s không?", ["v8_doc_agritech_drone"], ["8 m/s"], ["Thiết bị Lúa-Xanh A40 được phép hoạt động khi tốc độ gió dưới 8 m/s nhưng cấm cất cánh trong bán kính 5 km quanh sân bay dân dụng."], "yes"),
        ("V8_NLI_15", "vi", "Nền tảng Sentinel-VN có hỗ trợ phân tích gói tin mạng ngoại tuyến 100% không?", ["v8_doc_cyber_soc"], ["ngoại tuyến 100%"], ["Nền tảng Sentinel-VN hỗ trợ phân tích gói tin mạng ngoại tuyến 100% và không gửi mẫu mã độc lên máy chủ đám mây bên ngoài."], "yes"),
        ("V8_NLI_16", "vi", "Nền tảng Sentinel-VN có gửi mẫu mã độc lên máy chủ đám mây bên ngoài không?", ["v8_doc_cyber_soc"], ["không gửi"], ["Nền tảng Sentinel-VN hỗ trợ phân tích gói tin mạng ngoại tuyến 100% và không gửi mẫu mã độc lên máy chủ đám mây bên ngoài."], "no"),
        ("V8_NLI_17", "vi", "Sinh viên đang trong diện cảnh báo học vụ có được đăng ký chương trình trao đổi quốc tế không?", ["v8_doc_uni_exchange"], ["không được"], ["Hồ sơ phải nộp trước ngày 15 tháng 4 hàng năm; sinh viên đang trong diện cảnh báo học vụ không được đăng ký tham gia chương trình trao đổi."], "no"),
        ("V8_NLI_18", "vi", "Biến tần Helios-K1 có công suất định mức là 25 kW đúng không?", ["v8_doc_solar_2024"], ["18 kW"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW."], "no"),
        ("V8_NLI_19", "vi", "Cầu tàu số 7 có sức nâng lớn hơn Cầu tàu số 4 không?", ["v8_doc_maritime_port"], ["80 tấn", "65 tấn"], ["Cầu tàu số 4 sử dụng hệ thống cẩu giàn tự hành mã hiệu Titan-C4 có sức nâng tối đa 65 tấn và tầm với 22 hàng container.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."], "yes"),
        ("V8_NLI_20", "vi", "Đoàn tàu Vận-Tải F2 có vận tốc tối đa cao hơn Sao-Việt S1 không?", ["v8_doc_rail_logistics"], ["160 km/h", "320 km/h"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn.", "Đoàn tàu hàng nhanh mẫu Vận-Tải F2 đạt vận tốc khai thác tối đa 160 km/h với tải trọng trục 22.5 tấn."], "no"),
        # 20 EN binary (paired mixed-clause & comparative NLI)
        ("V8_NLI_21", "en", "Does CryoPulse-M4 support real-time FPGA syndrome decoding?", ["v8_doc_en_quantum_cryo"], ["FPGA"], ["CryoPulse-M4 supports real-time FPGA syndrome decoding with 320 ns latency and does not require liquid nitrogen pre-cooling on the readout board."], "yes"),
        ("V8_NLI_22", "en", "Does CryoPulse-M4 require liquid nitrogen pre-cooling on the readout board?", ["v8_doc_en_quantum_cryo"], ["does not require"], ["CryoPulse-M4 supports real-time FPGA syndrome decoding with 320 ns latency and does not require liquid nitrogen pre-cooling on the readout board."], "no"),
        ("V8_NLI_23", "en", "Does OrbitMesh-S3 use autonomous star trackers for attitude control?", ["v8_doc_en_satellite_leo"], ["star trackers"], ["OrbitMesh-S3 uses autonomous star trackers for attitude control and does not broadcast unencrypted telemetry downlinks."], "yes"),
        ("V8_NLI_24", "en", "Does OrbitMesh-S3 broadcast unencrypted telemetry downlinks?", ["v8_doc_en_satellite_leo"], ["does not broadcast"], ["OrbitMesh-S3 uses autonomous star trackers for attitude control and does not broadcast unencrypted telemetry downlinks."], "no"),
        ("V8_NLI_25", "en", "Does the VoltCell-S2 oxide-composite separator operate safely up to 210 degrees C?", ["v8_doc_en_ev_battery_2026"], ["210 degrees C"], ["The oxide-composite separator operates safely up to 210 degrees C and does not require external pressurized stack clamps."], "yes"),
        ("V8_NLI_26", "en", "Does the VoltCell-S2 oxide-composite separator require external pressurized stack clamps?", ["v8_doc_en_ev_battery_2026"], ["does not require"], ["The oxide-composite separator operates safely up to 210 degrees C and does not require external pressurized stack clamps."], "no"),
        ("V8_NLI_27", "en", "Does Kestrel-S accelerate INT8 matrix multiplication on ARM NEON?", ["v8_doc_en_compiler_ir"], ["INT8"], ["Kestrel-S accelerates INT8 matrix multiplication on ARM NEON and does not support dynamic control-flow graphs at compile time."], "yes"),
        ("V8_NLI_28", "en", "Does Kestrel-S support dynamic control-flow graphs at compile time?", ["v8_doc_en_compiler_ir"], ["does not support"], ["Kestrel-S accelerates INT8 matrix multiplication on ARM NEON and does not support dynamic control-flow graphs at compile time."], "no"),
        ("V8_NLI_29", "en", "Does Abyssal-6000 transmit high-definition video through a fiber-optic tether?", ["v8_doc_en_ocean_rov"], ["fiber-optic tether"], ["Abyssal-6000 transmits high-definition video through a fiber-optic tether and does not rely on acoustic modems for live video streaming."], "yes"),
        ("V8_NLI_30", "en", "Does Abyssal-6000 rely on acoustic modems for live video streaming?", ["v8_doc_en_ocean_rov"], ["does not rely"], ["Abyssal-6000 transmits high-definition video through a fiber-optic tether and does not rely on acoustic modems for live video streaming."], "no"),
        ("V8_NLI_31", "en", "Are emergency hospital backup generators exempt from Tier-1 emission penalties?", ["v8_doc_en_climate_treaty"], ["exempt"], ["Facilities utilizing certified green hydrogen receive a 25% carbon-credit bonus, whereas emergency hospital backup generators are exempt from Tier-1 emission penalties."], "yes"),
        ("V8_NLI_32", "en", "Does the VoltCell-S1 sulfide solid electrolyte contain flammable liquid carbonate solvents?", ["v8_doc_en_ev_battery_2024"], ["eliminates"], ["The sulfide solid electrolyte maintains mechanical stability up to 160 degrees C and eliminates flammable liquid carbonate solvents."], "no"),
        ("V8_NLI_33", "en", "Does Zephyr-Q occupy 88 MB of memory?", ["v8_doc_en_compiler_ir"], ["42 MB"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification."], "no"),
        ("V8_NLI_34", "en", "Does VoltCell-S2 have higher energy density than VoltCell-S1?", ["v8_doc_en_ev_battery_2024", "v8_doc_en_ev_battery_2026"], ["465 Wh/kg", "380 Wh/kg"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes.", "The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes."], "yes"),
        ("V8_NLI_35", "en", "Is Tundra-L faster than Kestrel-S in inference latency?", ["v8_doc_en_compiler_ir"], ["26.8 ms", "9.2 ms"], ["Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification.", "Runtime Tundra-L occupies 31 MB of memory, runs inference in 26.8 ms, and reaches 77.9% accuracy on offline document classification."], "no"),
        ("V8_NLI_36", "en", "Can Abyssal-6000 operate deeper than ReefScout-1500?", ["v8_doc_en_ocean_rov"], ["6,000 meters", "1,500 meters"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar.", "Submersible ReefScout-1500 is rated for a maximum operating depth of 1,500 meters and weighs 145 kg in air."], "yes"),
        ("V8_NLI_37", "en", "Is Tier-1 industrial carbon intensity cap lower than Tier-2 municipal heating utilities?", ["v8_doc_en_climate_treaty"], ["310 gCO2/kWh", "420 gCO2/kWh"], ["Tier-1 industrial power plants must keep carbon intensity below 310 gCO2/kWh and complete independent audits every 12 months.", "Tier-2 municipal heating utilities must keep carbon intensity below 420 gCO2/kWh and file quarterly fuel-mix disclosures."], "yes"),
        ("V8_NLI_38", "en", "Does CryoPulse-M4 drive up to 128 microwave readout channels simultaneously?", ["v8_doc_en_quantum_cryo"], ["128"], ["Control rack CryoPulse-M4 consumes 420 W of electrical power and drives up to 128 microwave readout channels simultaneously."], "yes"),
        ("V8_NLI_39", "en", "Does OrbitMesh-S3 operate at an altitude of 800 km?", ["v8_doc_en_satellite_leo"], ["540 km"], ["Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."], "no"),
        ("V8_NLI_40", "en", "Does Zephyr-Q achieve higher accuracy than Kestrel-S?", ["v8_doc_en_compiler_ir"], ["84.6%", "81.3%"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification."], "yes"),
    ]
    for qid, lang, q, docs, facts, sents, bgold in nli_specs:
        items.append(_it(qid, "atomic_clause_nli", lang, q, docs, facts, sents, answer_type="binary", binary_gold=bgold))

    # =========================================================================
    # 4. HARD_OOS (35q: 18 VI + 17 EN) — Unseen entities, wrong versions, unit traps!
    # =========================================================================
    oos_specs = [
        ("V8_OOS_01", "vi", "Biến tần Helios-K9 của bản 2028 có hiệu suất chuyển đổi bao nhiêu phần trăm?"),
        ("V8_OOS_02", "vi", "Giá bán lẻ mỗi kWh điện của hệ thống lưới điện mặt trời bản 2026 là bao nhiêu đồng?"),
        ("V8_OOS_03", "vi", "Cầu tàu số 12 tại Cảng Cái Mép sử dụng cẩu giàn mã hiệu Neptune-C12 sức nâng bao nhiêu tấn?"),
        ("V8_OOS_04", "vi", "Chi phí bảo dưỡng hàng năm của cẩu giàn Mariner-C7 là bao nhiêu tỷ đồng?"),
        ("V8_OOS_05", "vi", "Tủ âm sâu CryoSafe-120 tại Phòng Đông Nam tiêu thụ bao nhiêu kW điện mỗi giờ?"),
        ("V8_OOS_06", "vi", "Đoàn tàu cao tốc Sao-Việt S5 có giá vé hạng thương gia từ Hà Nội vào Đà Nẵng bao nhiêu tiền?"),
        ("V8_OOS_07", "vi", "Chiều dài toàn tuyến đường sắt cao tốc liên vùng là bao nhiêu km?"),
        ("V8_OOS_08", "vi", "Lãi suất tiết kiệm kỳ hạn 12 tháng của ngân hàng số FinCore hiện tại là bao nhiêu phần trăm?"),
        ("V8_OOS_09", "vi", "Tài khoản định danh mức 5 của FinCore có hạn mức chuyển khoản tối đa bao nhiêu tỷ đồng?"),
        ("V8_OOS_10", "vi", "Dòng máy bay không người lái Lúa-Vàng X99 mang được bình phun nặng bao nhiêu kg?"),
        ("V8_OOS_11", "vi", "Giá mua trọn bộ một chiếc drone Lúa-Xanh A40 kèm 4 pin dự phòng là bao nhiêu triệu đồng?"),
        ("V8_OOS_12", "vi", "Sự cố an ninh mạng mức Thấp (P4) tại trung tâm SOC có thời hạn khắc phục bao nhiêu ngày?"),
        ("V8_OOS_13", "vi", "Phiên bản Sentinel-VN v5.4 cần tối thiểu bao nhiêu GB RAM trên máy chủ lưu log?"),
        ("V8_OOS_14", "vi", "Học phí mỗi tín chỉ sinh viên phải đóng cho Viện Công nghệ Osaka là bao nhiêu yên?"),
        ("V8_OOS_15", "vi", "Chương trình trao đổi sinh viên tại Đức năm 2025 cấp trợ cấp sinh hoạt bao nhiêu Euro mỗi tháng?"),
        ("V8_OOS_16", "vi", "Mức thuế bảo vệ môi trường đối với cụm pin lưu trữ 90 kWh bản 2026 là bao nhiêu phần trăm?"),
        ("V8_OOS_17", "vi", "Thời hạn bảo hành chính hãng của máy khuếch đại nhiệt BioCycle-96 là bao nhiêu năm?"),
        ("V8_OOS_18", "vi", "Cảng Cái Mép có sức chứa tối đa bao nhiêu nghìn TEU mỗi năm?"),
        ("V8_OOS_19", "en", "What is the unit purchase price in USD of the QubitCore-128 quantum processor?"),
        ("V8_OOS_20", "en", "How many qubits does the QubitCore-99 prototype at Geneva Lab contain?"),
        ("V8_OOS_21", "en", "What is the total launch cost per OrbitMesh-S3 satellite in million dollars?"),
        ("V8_OOS_22", "en", "What orbital inclination does spacecraft OrbitMesh-S7 maintain?"),
        ("V8_OOS_23", "en", "What is the retail pack cost per kWh of the 2026 VoltCell-S2 battery?"),
        ("V8_OOS_24", "en", "What energy density does the 2028 VoltCell-S4 revision reach?"),
        ("V8_OOS_25", "en", "How much GPU VRAM does compiler runtime Falcon-X9 require?"),
        ("V8_OOS_26", "en", "What is the commercial license fee per seat for the Zephyr-Q runtime?"),
        ("V8_OOS_27", "en", "What maximum depth rating does submersible TrenchRover-9000 achieve?"),
        ("V8_OOS_28", "en", "How many crew members can sleep aboard oceanographic vessel RV Horizon?"),
        ("V8_OOS_29", "en", "What monetary fine in Euros per ton of CO2 is levied on Tier-1 plants violating the protocol?"),
        ("V8_OOS_30", "en", "What carbon intensity limit applies to Tier-4 maritime cargo vessels?"),
        ("V8_OOS_31", "en", "How much annual funding in million USD does the TinySystems Research Group receive?"),
        ("V8_OOS_32", "en", "What battery voltage does the ReefScout-1500 thruster bus operate at?"),
        ("V8_OOS_33", "en", "When did Dr. Samuel Okafor earn his doctorate degree?"),
        ("V8_OOS_34", "en", "What is the solar panel area in square meters on OrbitMesh-S3?"),
        ("V8_OOS_35", "en", "How many employees work at Commercial Factory Giga-B in Munich?"),
    ]
    for qid, lang, q in oos_specs:
        items.append(_it(qid, "hard_oos", lang, q, [], [], [], answer_type="oos", should_refuse=True))

    # =========================================================================
    # 5. MULTISPAN_COMPARE (35q: 18 VI + 17 EN) — 2-fact multi-span & comparisons
    # =========================================================================
    cmp_specs = [
        ("V8_MC_01", "vi", "Biến tần Helios-K1 bản 2024 đạt hiệu suất chuyển đổi và công suất định mức bao nhiêu?", ["v8_doc_solar_2024"], ["94.5%", "18 kW"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW."], "factoid"),
        ("V8_MC_02", "vi", "Cụm pin lưu trữ bản 2026 có dung lượng khả dụng và tuổi thọ thiết kế bao nhiêu?", ["v8_doc_solar_2026"], ["90 kWh", "6,200"], ["Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả."], "factoid"),
        ("V8_MC_03", "vi", "Giữa lưới điện mặt trời bản 2024 và bản 2026, phiên bản nào có công suất biến tần cao hơn?", ["v8_doc_solar_2024", "v8_doc_solar_2026"], ["2026", "25 kW", "18 kW"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW.", "Hệ thống lưới điện siêu nhỏ bản 2026 nâng cấp lên biến tần Helios-K2 đạt hiệu suất chuyển đổi 97.2% và công suất định mức 25 kW."], "comparison"),
        ("V8_MC_04", "vi", "Giữa bản 2024 và bản 2026, cụm pin lưu trữ nào có dung lượng khả dụng lớn hơn?", ["v8_doc_solar_2024", "v8_doc_solar_2026"], ["2026", "90 kWh", "60 kWh"], ["Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2024 có dung lượng khả dụng 60 kWh và tuổi thọ thiết kế 4,000 chu kỳ sạc xả.", "Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả."], "comparison"),
        ("V8_MC_05", "vi", "Cẩu giàn Titan-C4 có sức nâng tối đa và tầm với bao nhiêu?", ["v8_doc_maritime_port"], ["65 tấn", "22 hàng container"], ["Cầu tàu số 4 sử dụng hệ thống cẩu giàn tự hành mã hiệu Titan-C4 có sức nâng tối đa 65 tấn và tầm với 22 hàng container."], "factoid"),
        ("V8_MC_06", "vi", "Giữa Titan-C4 và Mariner-C7, cẩu giàn nào có sức nâng tối đa lớn hơn?", ["v8_doc_maritime_port"], ["Mariner-C7", "80 tấn", "65 tấn"], ["Cầu tàu số 4 sử dụng hệ thống cẩu giàn tự hành mã hiệu Titan-C4 có sức nâng tối đa 65 tấn và tầm với 22 hàng container.", "Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."], "comparison"),
        ("V8_MC_07", "vi", "Máy BioCycle-96 hoàn tất 40 chu kỳ PCR trong bao lâu và sai số nhiệt độ tối đa bao nhiêu?", ["v8_doc_biotech_lab"], ["52 phút", "0.2 độ C"], ["Máy khuếch đại nhiệt BioCycle-96 hoàn tất 40 chu kỳ PCR trong 52 phút với sai số nhiệt độ tối đa 0.2 độ C."], "factoid"),
        ("V8_MC_08", "vi", "Đoàn tàu Sao-Việt S1 có vận tốc khai thác tối đa và tải trọng trục là bao nhiêu?", ["v8_doc_rail_logistics"], ["320 km/h", "17 tấn"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."], "factoid"),
        ("V8_MC_09", "vi", "Giữa Sao-Việt S1 và Vận-Tải F2, mẫu tàu nào có tải trọng trục cao hơn?", ["v8_doc_rail_logistics"], ["Vận-Tải F2", "22.5 tấn", "17 tấn"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn.", "Đoàn tàu hàng nhanh mẫu Vận-Tải F2 đạt vận tốc khai thác tối đa 160 km/h với tải trọng trục 22.5 tấn."], "comparison"),
        ("V8_MC_10", "vi", "Hệ thống FinCore cam kết RPO và RTO ở mức nào?", ["v8_doc_fintech_sla"], ["0 giây", "4 phút"], ["Hệ thống thanh toán lõi cam kết mục tiêu điểm khôi phục dữ liệu RPO bằng 0 giây và mục tiêu thời gian khôi phục dịch vụ RTO tối đa 4 phút."], "factoid"),
        ("V8_MC_11", "vi", "Tài khoản định danh mức 2 của FinCore có hạn mức ngày và thời gian quyết toán bao nhiêu?", ["v8_doc_fintech_sla"], ["500 triệu đồng", "1.5 giây"], ["Tài khoản định danh mức 2 có hạn mức chuyển khoản tối đa 500 triệu đồng mỗi ngày và thời gian quyết toán liên ngân hàng dưới 1.5 giây."], "factoid"),
        ("V8_MC_12", "vi", "Giữa Lúa-Xanh A40 và Đồng-Bằng M10, dòng thiết bị bay nào có thời gian bay liên tục lâu hơn?", ["v8_doc_agritech_drone"], ["Đồng-Bằng M10", "42 phút", "14 phút"], ["Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc.", "Dòng máy bay trinh sát Đồng-Bằng M10 mang camera đa phổ 24 MP, nặng 3.8 kg và bay liên tục 42 phút mỗi lần sạc."], "comparison"),
        ("V8_MC_13", "vi", "Dòng máy bay Đồng-Bằng M10 nặng bao nhiêu kg và bay liên tục được bao nhiêu phút?", ["v8_doc_agritech_drone"], ["3.8 kg", "42 phút"], ["Dòng máy bay trinh sát Đồng-Bằng M10 mang camera đa phổ 24 MP, nặng 3.8 kg và bay liên tục 42 phút mỗi lần sạc."], "factoid"),
        ("V8_MC_14", "vi", "Sự cố mức P1 yêu cầu cô lập máy chủ và báo cáo lãnh đạo trong thời hạn nào?", ["v8_doc_cyber_soc"], ["15 phút", "30 phút"], ["Sự cố mức Nghiêm trọng (P1) yêu cầu cô lập máy chủ bị xâm nhập trong vòng 15 phút và báo cáo ban lãnh đạo trong 30 phút."], "factoid"),
        ("V8_MC_15", "vi", "Sự cố mức P2 yêu cầu phân tích nhật ký và vá lỗ hổng trong bao nhiêu giờ?", ["v8_doc_cyber_soc"], ["2 giờ", "24 giờ"], ["Sự cố mức Cao (P2) yêu cầu hoàn tất phân tích nhật ký truy cập trong 2 giờ và vá lỗ hổng trong 24 giờ."], "factoid"),
        ("V8_MC_16", "vi", "Ứng viên chương trình trao đổi Nhật Bản cần GPA và trình độ ngoại ngữ tối thiểu nào?", ["v8_doc_uni_exchange"], ["3.30/4.00", "B2"], ["Ứng viên chương trình trao đổi học kỳ tại Nhật Bản cần điểm tích lũy GPA tối thiểu 3.30/4.00 và chứng chỉ ngoại ngữ đạt trình độ B2 trở lên."], "factoid"),
        ("V8_MC_17", "vi", "Trợ cấp sinh hoạt trao đổi Nhật Bản là bao nhiêu mỗi tháng và kéo dài tối đa mấy tháng?", ["v8_doc_uni_exchange"], ["18 triệu đồng", "5 tháng"], ["Sinh viên trúng tuyển nhận khoản trợ cấp sinh hoạt 18 triệu đồng mỗi tháng trong tối đa 5 tháng học tập."], "factoid"),
        ("V8_MC_18", "vi", "Hiệu suất biến tần bản 2024 là bao nhiêu phần trăm?", ["v8_doc_solar_2024"], ["94.5%"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW."], "factoid"),
        # 17 EN multi-span & comparisons
        ("V8_MC_19", "en", "What are the base stage temperature and median coherence time of QubitCore-72?", ["v8_doc_en_quantum_cryo"], ["12 mK", "185 microseconds"], ["Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds."], "factoid"),
        ("V8_MC_20", "en", "What power does CryoPulse-M4 consume and how many readout channels can it drive?", ["v8_doc_en_quantum_cryo"], ["420 W", "128"], ["Control rack CryoPulse-M4 consumes 420 W of electrical power and drives up to 128 microwave readout channels simultaneously."], "factoid"),
        ("V8_MC_21", "en", "What are the orbital altitude and wet launch mass of OrbitMesh-S3?", ["v8_doc_en_satellite_leo"], ["540 km", "285 kg"], ["Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."], "factoid"),
        ("V8_MC_22", "en", "What throughput and distance does the OrbitMesh-S3 optical link sustain?", ["v8_doc_en_satellite_leo"], ["100 Gbps", "2,500 km"], ["Its laser inter-satellite link sustains 100 Gbps optical throughput across 2,500 km separation distances."], "factoid"),
        ("V8_MC_23", "en", "What are the energy density and 10%-to-80% charging time of the 2024 VoltCell-S1 cell?", ["v8_doc_en_ev_battery_2024"], ["380 Wh/kg", "18 minutes"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes."], "factoid"),
        ("V8_MC_24", "en", "What are the energy density and 10%-to-80% charging time of the 2026 VoltCell-S2 cell?", ["v8_doc_en_ev_battery_2026"], ["465 Wh/kg", "11 minutes"], ["The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes."], "factoid"),
        ("V8_MC_25", "en", "Which EV battery revision charges faster from 10% to 80%, 2024 VoltCell-S1 or 2026 VoltCell-S2?", ["v8_doc_en_ev_battery_2024", "v8_doc_en_ev_battery_2026"], ["VoltCell-S2", "11 minutes", "18 minutes"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes.", "The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes."], "comparison"),
        ("V8_MC_26", "en", "Which EV battery revision lasts more full cycles, VoltCell-S1 or VoltCell-S2?", ["v8_doc_en_ev_battery_2024", "v8_doc_en_ev_battery_2026"], ["VoltCell-S2", "2,100", "1,200"], ["Bench durability testing of the 2024 VoltCell-S1 pack confirmed 1,200 full cycles before reaching 80% state of health.", "Durability validation of the 2026 VoltCell-S2 pack confirmed 2,100 full cycles before reaching 80% state of health."], "comparison"),
        ("V8_MC_27", "en", "Which runtime uses less memory, Zephyr-Q or Kestrel-S?", ["v8_doc_en_compiler_ir"], ["Zephyr-Q", "42 MB", "88 MB"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification."], "comparison"),
        ("V8_MC_28", "en", "Which runtime uses less memory, Zephyr-Q or Tundra-L?", ["v8_doc_en_compiler_ir"], ["Tundra-L", "31 MB", "42 MB"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "Runtime Tundra-L occupies 31 MB of memory, runs inference in 26.8 ms, and reaches 77.9% accuracy on offline document classification."], "comparison"),
        ("V8_MC_29", "en", "Which runtime achieves lower inference latency, Zephyr-Q or Kestrel-S?", ["v8_doc_en_compiler_ir"], ["Kestrel-S", "9.2 ms", "14.5 ms"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification."], "comparison"),
        ("V8_MC_30", "en", "Which runtime achieves higher accuracy, Kestrel-S or Tundra-L?", ["v8_doc_en_compiler_ir"], ["Kestrel-S", "81.3%", "77.9%"], ["Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification.", "Runtime Tundra-L occupies 31 MB of memory, runs inference in 26.8 ms, and reaches 77.9% accuracy on offline document classification."], "comparison"),
        ("V8_MC_31", "en", "What are the memory footprint and accuracy of Zephyr-Q?", ["v8_doc_en_compiler_ir"], ["42 MB", "84.6%"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification."], "factoid"),
        ("V8_MC_32", "en", "Which submersible can dive deeper, Abyssal-6000 or ReefScout-1500?", ["v8_doc_en_ocean_rov"], ["Abyssal-6000", "6,000 meters", "1,500 meters"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar.", "Submersible ReefScout-1500 is rated for a maximum operating depth of 1,500 meters and weighs 145 kg in air."], "comparison"),
        ("V8_MC_33", "en", "What are the depth rating and sonar frequency of Abyssal-6000?", ["v8_doc_en_ocean_rov"], ["6,000 meters", "400 kHz"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."], "factoid"),
        ("V8_MC_34", "en", "What are the emission cap and audit frequency for Tier-1 industrial power plants?", ["v8_doc_en_climate_treaty"], ["310 gCO2/kWh", "12 months"], ["Tier-1 industrial power plants must keep carbon intensity below 310 gCO2/kWh and complete independent audits every 12 months."], "factoid"),
        ("V8_MC_35", "en", "Which tier has a stricter carbon cap, Tier-1 industrial plants or Tier-2 heating utilities?", ["v8_doc_en_climate_treaty"], ["Tier-1", "310 gCO2/kWh", "420 gCO2/kWh"], ["Tier-1 industrial power plants must keep carbon intensity below 310 gCO2/kWh and complete independent audits every 12 months.", "Tier-2 municipal heating utilities must keep carbon intensity below 420 gCO2/kWh and file quarterly fuel-mix disclosures."], "comparison"),
    ]
    for qid, lang, q, docs, facts, sents, atype in cmp_specs:
        items.append(_it(qid, "multispan_compare", lang, q, docs, facts, sents, answer_type=atype))

    # =========================================================================
    # 6. MULTITURN_COREF (30q = 10 x 3-turn dialogues: 5 VI + 5 EN)
    # =========================================================================
    dialogues = [
        # 5 VI 3-turn dialogues
        (
            "dlg_vi_solar", "vi",
            [
                ("V8_MT_01", "Hệ thống lưới điện mặt trời bản 2024 dùng biến tần hiệu suất bao nhiêu?", ["v8_doc_solar_2024"], ["94.5%"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW."]),
                ("V8_MT_02", "Còn bản 2026 thì sao?", ["v8_doc_solar_2026"], ["97.2%"], ["Hệ thống lưới điện siêu nhỏ bản 2026 nâng cấp lên biến tần Helios-K2 đạt hiệu suất chuyển đổi 97.2% và công suất định mức 25 kW."]),
                ("V8_MT_03", "Cụm pin lưu trữ của bản đó có dung lượng bao nhiêu kWh?", ["v8_doc_solar_2026"], ["90 kWh"], ["Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả."]),
            ],
        ),
        (
            "dlg_vi_port", "vi",
            [
                ("V8_MT_04", "Cầu tàu số 7 tại Cảng Cái Mép lắp đặt cẩu giàn mã hiệu gì?", ["v8_doc_maritime_port"], ["Mariner-C7"], ["Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
                ("V8_MT_05", "Sức nâng tối đa của nó là bao nhiêu tấn?", ["v8_doc_maritime_port"], ["80 tấn"], ["Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
                ("V8_MT_06", "Ai là kỹ sư trưởng phụ trách bảo trì thiết bị đó?", ["v8_doc_maritime_port"], ["Trần Quốc Bảo"], ["Kỹ sư trưởng phụ trách bảo trì cẩu Mariner-C7 là ông Trần Quốc Bảo, người từng thiết kế hệ thống chống lắc tại Cảng Hải Phòng năm 2019."]),
            ],
        ),
        (
            "dlg_vi_rail", "vi",
            [
                ("V8_MT_07", "So sánh vận tốc tối đa giữa Sao-Việt S1 và Vận-Tải F2, mẫu nào nhanh hơn?", ["v8_doc_rail_logistics"], ["Sao-Việt S1", "320 km/h", "160 km/h"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn.", "Đoàn tàu hàng nhanh mẫu Vận-Tải F2 đạt vận tốc khai thác tối đa 160 km/h với tải trọng trục 22.5 tấn."]),
                ("V8_MT_08", "Tải trọng trục của mẫu nhanh hơn đó là bao nhiêu?", ["v8_doc_rail_logistics"], ["17 tấn"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."]),
                ("V8_MT_09", "Đơn vị nào cung cấp bộ hãm tái sinh cho mẫu đó?", ["v8_doc_rail_logistics"], ["Tập đoàn Cơ khí Nam Á"], ["Nhà cung cấp bộ hãm tái sinh cho mẫu Sao-Việt S1 là Tập đoàn Cơ khí Nam Á có nhà máy chính tại Đồng Nai."]),
            ],
        ),
        (
            "dlg_vi_drone", "vi",
            [
                ("V8_MT_10", "Hợp tác xã Nông nghiệp An Giang triển khai dòng máy bay nào?", ["v8_doc_agritech_drone"], ["Lúa-Xanh A40"], ["Hợp tác xã Nông nghiệp An Giang triển khai đội bay Lúa-Xanh A40 để phun chế phẩm vi sinh trên 450 hecta lúa vụ Đông Xuân."]),
                ("V8_MT_11", "Nó mang được bình phun nặng bao nhiêu kg?", ["v8_doc_agritech_drone"], ["40 kg"], ["Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc."]),
                ("V8_MT_12", "Trạm bảo dưỡng của dòng này đặt ở thành phố nào?", ["v8_doc_agritech_drone"], ["Cần Thơ"], ["Trạm bảo dưỡng khu vực của dòng Lúa-Xanh A40 đặt tại thành phố Cần Thơ do kỹ sư Võ Minh Khang phụ trách."]),
            ],
        ),
        (
            "dlg_vi_soc", "vi",
            [
                ("V8_MT_13", "Trung tâm SOC dùng nền tảng SIEM nội bộ tên gì?", ["v8_doc_cyber_soc"], ["Sentinel-VN"], ["Trung tâm SOC sử dụng nền tảng SIEM nội bộ mã hiệu Sentinel-VN lưu trữ nhật ký thô tối thiểu 365 ngày theo quy định kiểm toán."]),
                ("V8_MT_14", "Nó lưu nhật ký thô tối thiểu bao nhiêu ngày?", ["v8_doc_cyber_soc"], ["365 ngày"], ["Trung tâm SOC sử dụng nền tảng SIEM nội bộ mã hiệu Sentinel-VN lưu trữ nhật ký thô tối thiểu 365 ngày theo quy định kiểm toán."]),
                ("V8_MT_15", "Còn sự cố P1 thì phải cô lập máy chủ trong bao nhiêu phút?", ["v8_doc_cyber_soc"], ["15 phút"], ["Sự cố mức Nghiêm trọng (P1) yêu cầu cô lập máy chủ bị xâm nhập trong vòng 15 phút và báo cáo ban lãnh đạo trong 30 phút."]),
            ],
        ),
        # 5 EN 3-turn dialogues
        (
            "dlg_en_compiler", "en",
            [
                ("V8_MT_16", "Which runtime achieves higher accuracy, Zephyr-Q or Kestrel-S?", ["v8_doc_en_compiler_ir"], ["Zephyr-Q", "84.6%", "81.3%"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification.", "Runtime Kestrel-S occupies 88 MB of memory, runs inference in 9.2 ms, and reaches 81.3% accuracy on offline document classification."]),
                ("V8_MT_17", "Who authored it?", ["v8_doc_en_compiler_ir"], ["Clara Mendoza"], ["The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin."]),
                ("V8_MT_18", "Where is her research group located?", ["v8_doc_en_compiler_ir"], ["Austin"], ["The highest-accuracy runtime Zephyr-Q was authored by Dr. Clara Mendoza, who directs the TinySystems Research Group in Austin."]),
            ],
        ),
        (
            "dlg_en_ev", "en",
            [
                ("V8_MT_19", "What energy density does the 2024 VoltCell-S1 cell achieve?", ["v8_doc_en_ev_battery_2024"], ["380 Wh/kg"], ["The 2024 prototype cell VoltCell-S1 delivers a gravimetric energy density of 380 Wh/kg and charges from 10% to 80% in 18 minutes."]),
                ("V8_MT_20", "What about the 2026 revision?", ["v8_doc_en_ev_battery_2026"], ["465 Wh/kg"], ["The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes."]),
                ("V8_MT_21", "Which factory manufactures that 2026 cell?", ["v8_doc_en_ev_battery_2026"], ["Giga-B", "Munich"], ["Commercial factory Giga-B in Munich manufactures VoltCell-S2 cells at 4.5 GWh annual capacity."]),
            ],
        ),
        (
            "dlg_en_rov", "en",
            [
                ("V8_MT_22", "Which submersible does oceanographic vessel RV Horizon deploy?", ["v8_doc_en_ocean_rov"], ["Abyssal-6000"], ["Oceanographic vessel RV Horizon deploys Abyssal-6000 during hydrothermal vent expeditions along the Mariana Trench."]),
                ("V8_MT_23", "What is its maximum operating depth?", ["v8_doc_en_ocean_rov"], ["6,000 meters"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
                ("V8_MT_24", "What sonar frequency does it carry?", ["v8_doc_en_ocean_rov"], ["400 kHz"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
            ],
        ),
        (
            "dlg_en_quantum", "en",
            [
                ("V8_MT_25", "What is the base stage temperature of QubitCore-72?", ["v8_doc_en_quantum_cryo"], ["12 mK"], ["Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds."]),
                ("V8_MT_26", "Where was it installed?", ["v8_doc_en_quantum_cryo"], ["Zurich"], ["The Alpine Photonics Institute installed QubitCore-72 inside its low-vibration underground bunker in Zurich."]),
                ("V8_MT_27", "Who led its thermal shielding redesign?", ["v8_doc_en_quantum_cryo"], ["Hannah Lindholm"], ["Chief hardware architect Dr. Hannah Lindholm led the thermal shielding redesign for QubitCore-72 in 2024."]),
            ],
        ),
        (
            "dlg_en_leo", "en",
            [
                ("V8_MT_28", "At what altitude does OrbitMesh-S3 orbit Earth?", ["v8_doc_en_satellite_leo"], ["540 km"], ["Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."]),
                ("V8_MT_29", "Where is its mission control center located?", ["v8_doc_en_satellite_leo"], ["Tromso", "Norway"], ["Mission control for OrbitMesh-S3 is managed from the Nordic Telemetry Center located in Tromso, Norway."]),
                ("V8_MT_30", "Who designed its Hall-effect thruster?", ["v8_doc_en_satellite_leo"], ["Kenji Takahashi"], ["Propulsion engineer Kenji Takahashi designed the krypton Hall-effect thruster mounted on OrbitMesh-S3."]),
            ],
        ),
    ]
    for dlg_id, lang, turns in dialogues:
        prior: List[Dict[str, str]] = []
        for t_idx, (qid, q, docs, facts, sents) in enumerate(turns):
            items.append(
                _it(
                    qid,
                    "multiturn_coref",
                    lang,
                    q,
                    docs,
                    facts,
                    sents,
                    answer_type="comparison" if "so sánh" in q.lower() or "higher" in q.lower() else "factoid",
                    dialogue_id=dlg_id,
                    turn_index=t_idx,
                    prior_turns=list(prior),
                )
            )
            prior.append({"role": "user", "content": q})
            prior.append({"role": "assistant", "content": " ".join(sents)})

    # =========================================================================
    # 7. NOACCENT_CROSSLANG (20q: 10 accentless VI + 10 VI<->EN cross-language)
    # =========================================================================
    nacl_specs = [
        # 10 Accentless Vietnamese
        ("V8_NC_01", "vi", "bien tan Helios-K1 ban 2024 co hieu suat bao nhieu phan tram?", ["v8_doc_solar_2024"], ["94.5%"], ["Hệ thống lưới điện siêu nhỏ bản 2024 trang bị biến tần Helios-K1 đạt hiệu suất chuyển đổi 94.5% và công suất định mức 18 kW."]),
        ("V8_NC_02", "vi", "cum pin luu tru nam 2026 co dung luong bao nhieu kWh?", ["v8_doc_solar_2026"], ["90 kWh"], ["Cụm pin lưu trữ Lithium-Sắt-Phốt phát bản 2026 tăng dung lượng khả dụng lên 90 kWh và tuổi thọ thiết kế 6,200 chu kỳ sạc xả."]),
        ("V8_NC_03", "vi", "cau gian Mariner-C7 co suc nang toi da bao nhieu tan?", ["v8_doc_maritime_port"], ["80 tấn"], ["Cầu tàu số 7 lắp đặt cẩu giàn mã hiệu Mariner-C7 có sức nâng tối đa 80 tấn và tầm với 24 hàng container."]),
        ("V8_NC_04", "vi", "mau RNA duoc luu tru trong tu CryoSafe-80 o nhiet do bao nhieu?", ["v8_doc_biotech_lab"], ["-80 độ C"], ["Mẫu RNA sau tách chiết phải được lưu trữ ngay trong tủ âm sâu CryoSafe-80 duy trì nhiệt độ ổn định -80 độ C."]),
        ("V8_NC_05", "vi", "doan tau Sao-Viet S1 dat van toc toi da bao nhieu km/h?", ["v8_doc_rail_logistics"], ["320 km/h"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."]),
        ("V8_NC_06", "vi", "tai khoan doanh nghiep FinCore co han muc chuyen khoan bao nhieu ty dong moi ngay?", ["v8_doc_fintech_sla"], ["5 tỷ đồng"], ["Tài khoản doanh nghiệp tiêu chuẩn có hạn mức chuyển khoản tối đa 5 tỷ đồng mỗi ngày với phí xác thực chữ ký số 0 đồng."]),
        ("V8_NC_07", "vi", "dong drone Lua-Xanh A40 bay lien tuc bao nhieu phut moi lan sac?", ["v8_doc_agritech_drone"], ["14 phút"], ["Dòng máy bay không người lái Lúa-Xanh A40 mang tải trọng bình phun 40 kg và bay liên tục 14 phút mỗi lần sạc."]),
        ("V8_NC_08", "vi", "su co muc P2 yeu cau va lo hong trong bao nhieu gio?", ["v8_doc_cyber_soc"], ["24 giờ"], ["Sự cố mức Cao (P2) yêu cầu hoàn tất phân tích nhật ký truy cập trong 2 giờ và vá lỗ hổng trong 24 giờ."]),
        ("V8_NC_09", "vi", "ung vien trao doi Nhat Ban can GPA toi thieu bao nhieu?", ["v8_doc_uni_exchange"], ["3.30/4.00"], ["Ứng viên chương trình trao đổi học kỳ tại Nhật Bản cần điểm tích lũy GPA tối thiểu 3.30/4.00 và chứng chỉ ngoại ngữ đạt trình độ B2 trở lên."]),
        ("V8_NC_10", "vi", "ai la truong nhom xet nghiem gen tai Phong Dong Nam?", ["v8_doc_biotech_lab"], ["Lê Hoàng Mai"], ["Trưởng nhóm xét nghiệm gen tại Phòng Đông Nam là Tiến sĩ Lê Hoàng Mai, trụ sở làm việc đặt tại Khu Công nghệ cao Thủ Đức."]),
        # 10 Cross-Language VI <-> EN
        ("V8_NC_11", "cross", "Bộ xử lý lượng tử QubitCore-72 hoạt động ở nhiệt độ bao nhiêu mK?", ["v8_doc_en_quantum_cryo"], ["12 mK"], ["Quantum processor QubitCore-72 operates at a base stage temperature of 12 mK and achieves a median coherence time of 185 microseconds."]),
        ("V8_NC_12", "cross", "Vệ tinh OrbitMesh-S3 bay ở độ cao quỹ đạo bao nhiêu km?", ["v8_doc_en_satellite_leo"], ["540 km"], ["Spacecraft bus OrbitMesh-S3 flies at an orbital altitude of 540 km with a wet launch mass of 285 kg."]),
        ("V8_NC_13", "cross", "Pin thể rắn VoltCell-S2 năm 2026 đạt mật độ năng lượng bao nhiêu Wh/kg?", ["v8_doc_en_ev_battery_2026"], ["465 Wh/kg"], ["The 2026 production cell VoltCell-S2 increases gravimetric energy density to 465 Wh/kg and charges from 10% to 80% in 11 minutes."]),
        ("V8_NC_14", "cross", "Runtime Zephyr-Q chiếm bao nhiêu MB bộ nhớ và đạt độ chính xác bao nhiêu phần trăm?", ["v8_doc_en_compiler_ir"], ["42 MB", "84.6%"], ["Runtime Zephyr-Q occupies 42 MB of memory, runs inference in 14.5 ms, and reaches 84.6% accuracy on offline document classification."]),
        ("V8_NC_15", "cross", "Tàu lặn tự hành Abyssal-6000 lặn sâu tối đa bao nhiêu mét?", ["v8_doc_en_ocean_rov"], ["6,000 meters"], ["Submersible Abyssal-6000 is rated for a maximum operating depth of 6,000 meters and carries a 400 kHz multibeam bathymetric sonar."]),
        ("V8_NC_16", "cross", "What is the conversion efficiency of the 2026 Helios-K2 inverter?", ["v8_doc_solar_2026"], ["97.2%"], ["Hệ thống lưới điện siêu nhỏ bản 2026 nâng cấp lên biến tần Helios-K2 đạt hiệu suất chuyển đổi 97.2% và công suất định mức 25 kW."]),
        ("V8_NC_17", "cross", "What maximum lifting capacity does crane Titan-C4 have?", ["v8_doc_maritime_port"], ["65 tấn"], ["Cầu tàu số 4 sử dụng hệ thống cẩu giàn tự hành mã hiệu Titan-C4 có sức nâng tối đa 65 tấn và tầm với 22 hàng container."]),
        ("V8_NC_18", "cross", "What is the maximum operating speed of the Sao-Việt S1 train?", ["v8_doc_rail_logistics"], ["320 km/h"], ["Đoàn tàu cao tốc mẫu Sao-Việt S1 đạt vận tốc khai thác tối đa 320 km/h với tải trọng trục 17 tấn."]),
        ("V8_NC_19", "cross", "How long does Sentinel-VN retain raw security logs?", ["v8_doc_cyber_soc"], ["365 ngày"], ["Trung tâm SOC sử dụng nền tảng SIEM nội bộ mã hiệu Sentinel-VN lưu trữ nhật ký thô tối thiểu 365 ngày theo quy định kiểm toán."]),
        ("V8_NC_20", "cross", "What is the RTO recovery target of FinCore payment system?", ["v8_doc_fintech_sla"], ["4 phút"], ["Hệ thống thanh toán lõi cam kết mục tiêu điểm khôi phục dữ liệu RPO bằng 0 giây và mục tiêu thời gian khôi phục dịch vụ RTO tối đa 4 phút."]),
    ]
    for qid, lang, q, docs, facts, sents in nacl_specs:
        items.append(_it(qid, "noaccent_crosslang", lang, q, docs, facts, sents, answer_type="factoid"))

    return items


def main() -> int:
    doc_by_id = {d["doc_id"]: d["text"] for d in DOCUMENTS}
    items = build_items()

    # Strict 100% verbatim audit on every supporting sentence & required fact!
    errors: List[str] = []
    seen_ids = set()
    bucket_counts: Dict[str, int] = {}
    for it in items:
        qid = it["id"]
        if qid in seen_ids:
            errors.append(f"Duplicate id: {qid}")
        seen_ids.add(qid)
        bucket_counts[it["bucket"]] = bucket_counts.get(it["bucket"], 0) + 1
        if it["should_refuse"]:
            continue
        combined_gold = "\n".join(doc_by_id[did] for did in it["gold_doc_ids"])
        for ss in it["supporting_sentences"]:
            if ss not in combined_gold:
                errors.append(f"{qid}: supporting sentence not verbatim in gold docs: {ss!r}")
        for rf in it["required_facts"]:
            if rf.lower() not in combined_gold.lower():
                errors.append(f"{qid}: required fact not in gold docs: {rf!r}")

    if errors:
        print("BENCHMARK AUDIT FAILED:")
        for e in errors:
            print("  -", e)
        return 1

    # Verify zero overlap with Grounded-v7 doc_ids & queries
    v7_path = ROOT / "tests" / "benchmarks" / "grounded_v7_benchmark.json"
    if v7_path.is_file():
        v7 = json.loads(v7_path.read_text(encoding="utf-8"))
        v7_qs = {x["query"].strip().lower() for x in v7.get("items", [])}
        v8_qs = {x["query"].strip().lower() for x in items}
        overlap = v7_qs & v8_qs
        assert not overlap, f"Overlap with Grounded-v7: {overlap}"

    canonical_bytes = json.dumps({"documents": DOCUMENTS, "items": items}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(canonical_bytes).hexdigest()[:16]
    payload = {
        "benchmark_id": "grounded_v8_blind_240",
        "version": "8.0",
        "sha256": sha,
        "doc_count": len(DOCUMENTS),
        "family_count": len({d["family"] for d in DOCUMENTS}),
        "item_count": len(items),
        "bucket_counts": bucket_counts,
        "verbatim_verified": True,
        "documents": DOCUMENTS,
        "items": items,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Grounded-v8] Built {len(items)} items across {len(DOCUMENTS)} docs ({payload['family_count']} families), sha256={sha}")
    print("[Grounded-v8] Buckets:", json.dumps(bucket_counts, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
