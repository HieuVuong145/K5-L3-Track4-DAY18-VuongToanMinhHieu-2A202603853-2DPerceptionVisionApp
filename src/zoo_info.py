"""Thẻ thông tin cho 10 loài trong danh mục sở thú.

Tình trạng bảo tồn theo Sách Đỏ IUCN (đánh giá gần nhất mà nhóm tra được, xem
https://www.iucnredlist.org). Mức nguy hiểm và khoảng cách là khuyến nghị chung cho khách
tham quan; luôn ưu tiên biển báo và hướng dẫn của nhân viên sở thú.
"""

from __future__ import annotations

CLASSES = ["bao", "gau_truc", "ha_ma", "ho", "huou_cao_co", "khi", "ngua_van", "su_tu", "te_giac", "voi"]

IUCN_VI = {
    "LC": "Ít quan tâm (LC)",
    "NT": "Sắp bị đe dọa (NT)",
    "VU": "Sắp nguy cấp (VU)",
    "EN": "Nguy cấp (EN)",
    "CR": "Cực kỳ nguy cấp (CR)",
}

DANGER_VI = {1: "Thấp", 2: "Trung bình", 3: "Cao", 4: "Rất cao"}

INFO: dict[str, dict] = {
    "su_tu": {
        "name_vi": "Sư tử", "emoji": "🦁", "scientific": "Panthera leo",
        "diet": "Ăn thịt: linh dương, ngựa vằn, trâu rừng.",
        "iucn": "VU", "danger": 4, "distance": "Luôn đứng sau hàng rào/kính, không thò tay qua lưới.",
        "fun_fact": "Tiếng gầm của sư tử nghe được từ xa khoảng 8 km.",
    },
    "ho": {
        "name_vi": "Hổ", "emoji": "🐯", "scientific": "Panthera tigris",
        "diet": "Ăn thịt: hươu, nai, lợn rừng.",
        "iucn": "EN", "danger": 4, "distance": "Luôn đứng sau hàng rào/kính, không gõ vào kính chuồng.",
        "fun_fact": "Mỗi con hổ có bộ vằn riêng, giống như vân tay của người.",
    },
    "bao": {
        "name_vi": "Báo hoa mai", "emoji": "🐆", "scientific": "Panthera pardus",
        "diet": "Ăn thịt: linh dương nhỏ, khỉ, chim; hay kéo mồi lên cây.",
        "iucn": "VU", "danger": 4, "distance": "Luôn đứng sau hàng rào/kính; báo leo trèo rất giỏi.",
        "fun_fact": "Báo hoa mai có thể kéo con mồi nặng hơn mình lên cành cây.",
    },
    "voi": {
        "name_vi": "Voi", "emoji": "🐘", "scientific": "Elephas maximus / Loxodonta africana",
        "diet": "Ăn cỏ: cỏ, lá, vỏ cây, trái cây; tới hơn 100 kg mỗi ngày.",
        "iucn": "EN", "danger": 3, "distance": "Giữ khoảng cách tối thiểu 3 m tới hàng rào; không cho ăn.",
        "fun_fact": "Vòi voi có khoảng 40.000 bó cơ.",
    },
    "te_giac": {
        "name_vi": "Tê giác", "emoji": "🦏", "scientific": "Ceratotherium simum / Rhinoceros unicornis",
        "diet": "Ăn cỏ: cỏ thấp (tê giác trắng), lá và cành non.",
        "iucn": "NT", "danger": 3, "distance": "Giữ khoảng cách 3 m tới hàng rào; tê giác có thể lao rất nhanh.",
        "fun_fact": "Sừng tê giác làm từ keratin, cùng chất với móng tay người.",
        "iucn_note": "Tê giác trắng: NT; tê giác Ấn Độ: VU.",
    },
    "ha_ma": {
        "name_vi": "Hà mã", "emoji": "🦛", "scientific": "Hippopotamus amphibius",
        "diet": "Ăn cỏ: gặm cỏ ban đêm, tới khoảng 40 kg mỗi đêm.",
        "iucn": "VU", "danger": 4, "distance": "Giữ khoảng cách 3 m tới mép hồ/kính; hà mã rất hung dữ.",
        "fun_fact": "Hà mã tiết ra chất nhờn màu đỏ giúp chống nắng.",
    },
    "huou_cao_co": {
        "name_vi": "Hươu cao cổ", "emoji": "🦒", "scientific": "Giraffa camelopardalis",
        "diet": "Ăn lá: chủ yếu lá cây keo trên cao.",
        "iucn": "VU", "danger": 2, "distance": "Chỉ cho ăn ở khu cho phép, theo hướng dẫn nhân viên.",
        "fun_fact": "Cổ hươu cao cổ chỉ có 7 đốt sống, bằng cổ người.",
    },
    "ngua_van": {
        "name_vi": "Ngựa vằn", "emoji": "🦓", "scientific": "Equus quagga",
        "diet": "Ăn cỏ: chủ yếu cỏ thân cao.",
        "iucn": "NT", "danger": 2, "distance": "Không đứng sau lưng ngựa vằn ở khu tiếp xúc; chúng đá rất mạnh.",
        "fun_fact": "Sọc vằn có thể giúp xua ruồi trâu và côn trùng hút máu.",
    },
    "gau_truc": {
        "name_vi": "Gấu trúc lớn", "emoji": "🐼", "scientific": "Ailuropoda melanoleuca",
        "diet": "Gần như chỉ ăn tre trúc: 12–38 kg mỗi ngày.",
        "iucn": "VU", "danger": 3, "distance": "Đứng sau kính/hàng rào; giữ yên lặng, không dùng đèn flash.",
        "fun_fact": "Gấu trúc có một 'ngón cái giả' để cầm tre.",
    },
    "khi": {
        "name_vi": "Khỉ (khỉ đuôi ngắn)", "emoji": "🐒", "scientific": "Macaca mulatta / Macaca fuscata",
        "diet": "Ăn tạp: trái cây, hạt, lá, côn trùng.",
        "iucn": "LC", "danger": 2, "distance": "Không cho ăn, cất kỹ đồ ăn, kính mát và điện thoại; khỉ hay giật đồ.",
        "fun_fact": "Khỉ Nhật Bản (Macaca fuscata) nổi tiếng vì ngâm suối nước nóng mùa đông.",
    },
}

assert sorted(INFO) == CLASSES
