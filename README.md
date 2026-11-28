# LAB04 — SVM biên mềm bằng SGD

**MSSV: 24521174**

## Phạm vi

Theo mục bài được ghi ở [repo Buổi 4 tham khảo](https://github.com/nguyennam22032006-del/TH_DS102.R11.2/tree/513f0d903378017f23e934d0586a5ed939ef7776/Buoi_4), thực hiện **Assignment 3 và Assignment 4**:

- Bài 3: SVM biên mềm tự viết bằng NumPy, học bằng SGD, đánh giá Precision, Recall, F1.
- Bài 4: SVM bằng thư viện, so sánh với bản NumPy.

Các notebook `preliminaries`, Lagrange/KKT và SMO là tài liệu lý thuyết. Bài 1–2 trong file đề tổng dùng SMO, không thuộc phạm vi suy ra từ repo trên. Không bổ sung bài SMO vào bài nộp này.

Cách chia file theo repo tham khảo: `SVM.py`, `main.py`, `assignment_4.py`. Triển khai được viết lại cho dữ liệu cá nhân, làm rõ mục tiêu tối ưu và phép so sánh; không khẳng định mọi dòng code là code giảng viên.

## Dữ liệu tái sử dụng từ LAB02

Theo thông báo lớp cho phép dùng dữ liệu tự thu thập, sử dụng lại **200 ảnh chữ số 0 và 1** trong bộ ảnh đã tải/thu thập ở LAB02. Mỗi lớp có 100 ảnh. Giữ nguyên `splits.csv` của LAB02: 80 train + 20 test mỗi lớp, tổng 160 train / 40 test. Không chia lại theo kết quả mô hình.

Nguồn cá nhân: [LAB02 tại commit cố định](https://github.com/RayButter/DS012.R11.CNVN/tree/12a1e14ae345ad21df8b0822c7f608329a92f203/LAB02/B%C3%A0i%201/tai_nguyen_Bai1/data/web_digits). Nguồn gốc là [HwD-1000 của Niklas Henning](https://github.com/niklashenning/hwd-1000-dataset), giấy phép MIT được kèm trong thư mục data.

Đây là dữ liệu công khai được thu thập bằng mã trong LAB02, **không phải chữ viết do sinh viên tự chụp hoặc tự gán nhãn**. `prepare_data.py` chỉ khôi phục tập con đã có, không được gọi là một lần crawl nguồn mới. `nguon_LAB02/crawl_data.py` giữ nguyên mã thu thập cũ để đối chiếu, không cần chạy trong LAB04. Việc ghi nhận điểm thưởng do giảng viên quyết định theo cách hiểu dữ liệu tự crawl của lớp.

Khác với bộ mẫu X-quang trong file đề, bài này là phân loại chữ số hai lớp theo quyền dùng dữ liệu riêng trong thông báo. Vẫn giữ yêu cầu **resize 512 × 512**. Chỉ dùng 0 và 1 vì mô hình SVM đang triển khai là nhị phân. Không dùng dữ liệu hockey LAB03.

Mã hóa `0 → -1`, `1 → +1`; lớp dương để tính Precision/Recall/F1 là **chữ số 1**.

## Tiền xử lý

Ảnh gốc có kích thước 28 × 28 và có kênh alpha. Ghép nền trắng trước khi chuyển grayscale, resize nearest-neighbor thành 512 × 512, đảo mức xám để nét chữ sáng trên nền tối, rồi flatten thành 262.144 đặc trưng. Resize không tạo thêm thông tin ảnh gốc.

Giữ ảnh trong RAM dưới dạng `uint8`, chỉ chuyển sang `float32` từng ảnh hoặc batch để giảm bộ nhớ. Cả hai mô hình dùng cùng hệ số:

$$s=\frac{4}{255\sqrt{d}},\quad d=512\times512.$$

Hệ số chỉ phụ thuộc số đặc trưng, không học từ tập test. CPU đủ cho 200 ảnh; các đoạn NumPy này không tự chạy trên GPU dù bật accelerator.

## Bài 3 — NumPy SGD

Với $y_i\in\{-1,1\}$, score $f(x)=w^Tx+b$, dự đoán theo dấu. Dùng hinge loss và L2:

$$J(w,b)=\frac12\|w\|^2+C\frac1N\sum_i\max(0,1-y_i f(x_i)).$$

Đây là phiên bản dùng **trung bình hinge loss**. Tài liệu thầy viết dạng tổng $\frac12\|w\|^2+C_{sum}\sum_i\ell_i$; hai dạng tương ứng khi $C_{sum}=C/N$. Với $C=100,N=160$, ta có $C_{sum}=0.625$. Không xem cùng giá trị số C ở hai quy ước là cùng mức phạt.

Mỗi epoch xáo trộn train bằng seed 42; $\eta_t=0.001/\sqrt{epoch+1}$. Với một mẫu:

- Luôn cập nhật $w\leftarrow(1-\eta_t)w$ do L2.
- Nếu $y_i(w^Tx_i+b)<1$: cộng $\eta_t C y_i x_i$ vào w và cộng $\eta_t C y_i$ vào b.
- Không regularize b.

Mặc định C = 100, 8 epoch, cùng các giá trị cơ sở ở repo tham khảo. `loss_fn` dùng cùng quy ước trung bình với công thức cập nhật. Metric của Bài 3 được tính trực tiếp bằng NumPy, không gọi mô hình hoặc metric sklearn.

## Bài 4 — Thư viện

Dùng `SGDClassifier(loss="hinge", penalty="l2")`, một SVM tuyến tính học bằng SGD; đây là thư viện được phép ở Assignment 4. Không dùng SMO hay SVC trong bài này.

Mục tiêu sklearn có dạng $\frac\alpha2\|w\|^2+\text{mean hinge}$. Đặt $\alpha=1/C$ để mục tiêu bằng $J/C$, có cùng nghiệm tối ưu. Đồng thời chọn learning rate thư viện $\eta_{sklearn}=C\eta_{NumPy}$ để cân bằng cả hệ số cập nhật, dùng cùng thứ tự xáo trộn, số epoch và hệ số scale. Sai khác do chi tiết số học/triển khai thư viện vẫn có thể xảy ra.

`partial_fit` xử lý từng batch 32 ảnh nhưng cập nhật SGD theo mẫu bên trong. Chỉ dùng train để fit. Test chỉ được dùng sau huấn luyện để tính metric. Cấu hình thư viện được thiết lập theo mục tiêu của mô hình, không chọn theo điểm test.

Tài liệu chính thức: [SGDClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html).

## Kết quả kiểm tra cục bộ

| Mô hình | Precision | Recall | F1 |
|---|---:|---:|---:|
| NumPy SGD | 1.0000 | 1.0000 | 1.0000 |
| sklearn SGDClassifier | 1.0000 | 1.0000 | 1.0000 |

Tập test chỉ có 40 ảnh, gồm 20 số 0 và 20 số 1. Kết quả 1.0 nghĩa là phân loại đúng các ảnh trong tập này; không chứng minh nhận diện hoàn hảo mọi chữ viết, không áp dụng kết luận này cho X-quang hoặc tất cả 10 chữ số. Không chỉnh seed, loại ảnh sai hoặc đổi test để đạt kết quả này.

Trên Colab có thể có khác biệt nhỏ theo phiên bản thư viện và số học. Giữ nguyên output thực của lần chạy, không thay bằng các số tham khảo trong README.

## Chạy

Mở `LAB04_24521174.ipynb` trên Google Colab bằng File → Upload notebook, bấm Connect rồi chạy 10 ô từ trên xuống. Không cần mount Drive, thêm dataset hay bật GPU. Ô cuối dùng `google.colab.files.download` để tải ZIP chứa code và dữ liệu; tải notebook có output riêng qua File → Download → Download .ipynb. Hướng dẫn ở `HUONG_DAN_COLAB.txt`.

Hoặc chạy từ thư mục repo:

```bash
python -m pip install -r requirements.txt
python prepare_data.py
python main.py
python assignment_4.py
```

CSV và 200 ảnh đã được kèm, nên nếu giải nén gói đầy đủ thì có thể bỏ bước `prepare_data.py` để chạy offline. Không đổi ảnh hay cách chia giữa hai bài.

## Repo và nộp bài

LAB04 là **một repo riêng**, ví dụ `LAB04_24521174`, đặt các file này ở gốc repo. Không thêm LAB04 vào repo LAB03 hoặc repo tổng cũ nếu quy định là mỗi LAB một repo.

Sau khi chạy Colab, tải notebook có kết quả và các file xuất về, commit vào repo mới. Xác nhận repo truy cập được rồi tạo `24521174.txt` chứa URL repo thật. Không kèm file txt với URL dự đoán chưa tồn tại. Không cần đưa môi trường Python, cache hoặc bản dữ liệu đã resize lên GitHub.
