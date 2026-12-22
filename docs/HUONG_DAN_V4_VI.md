# Hướng dẫn v4 (PhishVN) — tiếng Việt

## Cái gì thay đổi
* Kho mã được tổ chức thành module **M07** (mỗi thư mục một trách nhiệm): xem `docs/ARCHITECTURE.md`.
* Dữ liệu chính: PhishVN (gold+silver). Nhãn 1 gọi là `listed` (bị liệt kê bởi nguồn chống lừa đảo), không gọi là "phishing".
* Các số liệu hiện có đều là **thăm dò (exploratory)**, trên các dòng `dev`. Các dòng `final` và Eval-pool GoEmotions **vẫn đóng**.
* Phát hiện chính: bảo đảm theo lớp đúng khi dữ liệu cùng phân phối (control 0.949) nhưng **vỡ với lớp `listed` khi dịch chuyển thời gian** (0.187 so với 0.05).

## Việc bạn phải làm (không ai làm thay được)
1. Đọc từng nguồn trong `docs/LITERATURE_CHECK.md`, điền tác giả/đường dẫn/ngày mở, rồi đổi sang `STATUS: DONE` và `VERIFIED_BY_AUTHOR: yes`. Danh sách bổ sung là **chưa kiểm chứng**.
2. Quyết định headline (xem `docs/PHISHVN_PROTOCOL.md` mục 7).
3. Bỏ chữ DRAFT khỏi A-016 chỉ khi đã quyết định, commit và **push** trước khi mở `final`.

## Cập nhật GitHub (PowerShell, không dùng --force)
```powershell
cd <thư mục repo>
git status          # phải sạch; nếu không, commit hoặc stash trước
git pull
git checkout -b v4-phishvn
# 1) chép overlay (KHÔNG xoá gì; không dùng /MIR)
robocopy "<thư mục giải nén>\overlay" . /E
# 2) nối A-016 vào AMENDMENTS (nối thêm, không sửa chữ cũ)
Get-Content "<thư mục giải nén>\_APPLY\AMENDMENTS_APPEND_A016.md" -Raw | Add-Content -Path AMENDMENTS.md -Encoding utf8
# 3) đặt PhishVN vào data\raw\phishvn (git bỏ qua thư mục này)
.\scripts\windows\run.ps1 test
.\scripts\windows\run.ps1 p12          # hash roles.csv phải là 739d29f7...b983b9b7
.\scripts\windows\run.ps1 p13 --bronze # khoảng 6 phút; kết quả phải khớp results\p13_phishvn đã gửi
```
Nếu hash khác: dừng lại và gửi cho tôi kết quả (có thể do phiên bản pandas hoặc dữ liệu).
Sau đó tạo lại `results\MANIFEST.sha256` đúng cách bạn đã làm lần trước (SHA-256 mỗi file dưới `results/`, đường dẫn tương đối), kiểm tra lại, rồi:
```powershell
git add -A ; git status                 # xem lại: không có data\raw, không có logits
git commit -m "v4: module layout + PhishVN exploratory (A-016 draft)"
git tag v4.0-exploratory                # KHÔNG dùng lại v2.0
git push origin v4-phishvn --tags       # không --force
```
Gộp vào main bằng Pull Request trên GitHub khi bạn đã xem xong. Release/Zenodo: chỉ tạo bản mới nếu bạn đã bật tích hợp; tôi chưa kiểm chứng giao diện hiện tại.

## OSF
* **Không sửa** bản đăng ký đã có (doi 10.17605/OSF.IO/4C59A).
* Có thể tải `docs/PHISHVN_PROTOCOL.md`, `docs/ARCHITECTURE.md` và A-016 (DRAFT) lên dự án OSF như tài liệu làm việc.
* Chỉ tạo **đăng ký mới** cho A-016 SAU khi đã freeze (literature check xong, bỏ DRAFT, push, p13b --confirm, push). Chi tiết giao diện OSF tôi chưa kiểm chứng; hãy làm theo hướng dẫn hiện hành của OSF.

## Mở `final` (chỉ sau freeze)
`run.ps1 p13b` (dry run) -> `run.ps1 p13b --confirm` -> commit + push -> `run.ps1 p14` (kiểm tra) -> `run.ps1 p14 --open-final` (một lần duy nhất).

## Cập nhật A-017 (sau nhận xét kiểm định)
* Đã sửa: Tier E (xáo trộn mẫu), bỏ scheme/www khỏi đầu vào mô hình, lỗi đọc host của `lex_gbm`; thêm chẩn đoán gold/silver và đối chứng theo thời gian trong train+val.
* Chạy lại: `.\scripts\windows\run.ps1 test`, rồi `run.ps1 p13 --bronze --resume` (khoảng 7 phút), rồi `run.ps1 p15 --resume` (khoảng 8 phút). `--resume` giữ kết quả từng seed trong thư mục `_partial` (đã bị git bỏ qua).
* A-016 và A-017 vẫn là DRAFT. Chưa freeze, chưa mở `final`.
