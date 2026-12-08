# Danh sách trường dữ liệu IMDb cần giữ — TV1 → TV2

| File nguồn (.tsv.gz) | Trường cần giữ (tên cột gốc) | Ý nghĩa |
|---|---|---|
| `title.basics.tsv.gz` | `tconst` | IMDb ID của phim |
| | `titleType` | Loại phim |
| | `primaryTitle` | Tên phim |
| | `originalTitle` | Tên gốc |
| | `isAdult` | Phân loại phim người lớn |
| | `startYear` | Năm phát hành |
| | `runtimeMinutes` | Thời lượng (phút) |
| | `genres` | Thể loại |
| `title.ratings.tsv.gz` | `tconst` | IMDb ID của phim |
| | `averageRating` | Điểm IMDb — target |
| | `numVotes` | Số lượt đánh giá |
| `title.principals.tsv.gz` | `tconst` | IMDb ID của phim |
| | `nconst` | IMDb ID của người |
| | `ordering` | Thứ tự credit |
| | `category` | Vai trò (director, writer, actor, actress) |
| `name.basics.tsv.gz` | `nconst` | IMDb ID của người |
| | `primaryName` | Họ tên |
| | `birthYear` | Năm sinh |
| | `primaryProfession` | Nghề nghiệp chính |

**Khóa liên kết:** `tconst` (phim), `nconst` (nhân sự).
