
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
import os

from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
)


def build_pdf_report(result, image_data, filename):

    # Türkçe karakter desteği
    font_dirs = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
        Path("/usr/share/fonts/truetype/dejavu"),
    ]

    font_pairs = [
        ("arial.ttf", "arialbd.ttf"),
        ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    ]

    for folder in font_dirs:
        for regular, bold in font_pairs:
            if (
                (folder / regular).is_file()
                and (folder / bold).is_file()
            ):
                pdfmetrics.registerFont(
                    TTFont("ReportFont", str(folder / regular))
                )
                pdfmetrics.registerFont(
                    TTFont("ReportBold", str(folder / bold))
                )
                break
        else:
            continue
        break
    else:
        raise RuntimeError(
            "Türkçe karakter destekli font bulunamadı."
        )

    navy = colors.HexColor("#142B45")
    teal = colors.HexColor("#087E8B")
    light = colors.HexColor("#EDF3F8")
    muted = colors.HexColor("#53657A")

    styles = {
        "title": ParagraphStyle(
            "title",
            fontName="ReportBold",
            fontSize=21,
            leading=26,
            textColor=navy,
            spaceAfter=7,
        ),
        "heading": ParagraphStyle(
            "heading",
            fontName="ReportBold",
            fontSize=13,
            leading=17,
            textColor=teal,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="ReportFont",
            fontSize=9,
            leading=13,
            textColor=navy,
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "small",
            fontName="ReportFont",
            fontSize=8,
            leading=11,
            textColor=muted,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName="ReportFont",
            fontSize=8,
            leading=11,
            alignment=TA_CENTER,
            textColor=muted,
        ),
    }

    def p(value, style="body"):
        safe = escape(str(value)).replace("\n", "<br/>")
        return Paragraph(safe, styles[style])

    def table(rows, widths):

        t = Table(
            [[p(cell) for cell in row] for row in rows],
            colWidths=[w * mm for w in widths],
            repeatRows=1,
        )

        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), light),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [colors.white, colors.HexColor("#F7F9FC")],
            ),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, teal),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
        ]))

        return t

    def picture(source, caption):

        if source is None:
            return [
                p("Görsel oluşturulamadı.", "caption"),
                p(caption, "caption"),
            ]

        if isinstance(source, Image.Image):
            image = source.copy()
        else:
            with Image.open(BytesIO(source)) as opened:
                image = ImageOps.exif_transpose(opened).copy()

        image = image.convert("RGB")
        image.thumbnail((1200, 1200))

        width, height = image.size

        scale = min(
            78 * mm / width,
            52 * mm / height,
        )

        buffer = BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)

        return [
            PDFImage(
                buffer,
                width=width * scale,
                height=height * scale,
            ),
            Spacer(1, 2 * mm),
            p(caption, "caption"),
        ]

    def pair(left, right):

        t = Table(
            [[picture(*left), picture(*right)]],
            colWidths=[86 * mm, 86 * mm],
        )

        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BACKGROUND", (0, 0), (-1, -1), light),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.white),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))

        return t

    model = result.get("model", {})
    predictions = model.get("predictions", {})
    selected = model.get("selected_model")
    pred = predictions.get(selected)

    if pred:
        status = (
            "Manipülasyon şüphesi"
            if pred["prediction"] == "fake"
            else "Gerçek sınıfına eğilim"
        )

        decision = f"{pred['model_name']} | {status}"

    else:
        decision = model.get(
            "message",
            "Model tahmini oluşturulamadı.",
        )

    story = [

        p("Deepfake Forensics Agent", "title"),

        p("Adli görüntü analiz raporu", "small"),

        p(f"Dosya: {filename}"),

        p(
            "Rapor oluşturma: "
            + datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        ),

        p(
            f"SHA-256: {sha256(image_data).hexdigest()}",
            "small",
        ),

        p("Derin öğrenme değerlendirmesi", "heading"),

        p(decision),
    ]

    # Model karşılaştırması
    if predictions:

        rows = [[
            "Model",
            "Gerçek skoru",
            "Sahte skoru",
            "Tahmin",
        ]]

        for key, value in predictions.items():

            name = value["model_name"]

            if key == selected:
                name += " (seçilen)"

            rows.append([
                name,
                f"{value['real_score']:.2%}",
                f"{value['fake_score']:.2%}",
                (
                    "Sahte"
                    if value["prediction"] == "fake"
                    else "Gerçek"
                ),
            ])

        story.append(
            table(rows, [58, 38, 38, 38])
        )

    story.append(
        p(
            "Karar eşiği: 0.50. Skorlar kalibre "
            "edilmiş kesin doğruluk olasılıkları değildir.",
            "small",
        )
    )

    # Görüntüler ve Grad-CAM

    story.extend([

        p("Görüntü ve yüz incelemesi", "heading"),

        pair(
            (image_data, "Yüklenen görüntü"),
            (
                model.get("annotated_image"),
                "İncelenen yüz bölgesi",
            ),
        ),

        Spacer(1, 2 * mm),

        pair(
            (model.get("face_crop"), "Model girdisi"),
            (model.get("gradcam"), "Grad-CAM (RGB kolu)"),
        ),

        p(
            "Yüz sayısı: "
            + (
                str(model["face_count"])
                if model.get("face_count") is not None
                else "Belirtilmedi"
            )
            + (
                " | Önceden kırpılmış yüz girdisi"
                if model.get("manual_crop")
                else ""
            ),
            "small",
        ),

        p("Dijital adli analiz", "heading"),

        pair(
            (
                result.get("ela_bytes"),
                "ELA — sıkıştırma farkı",
            ),
            (
                result.get("fft_bytes"),
                "FFT — frekans spektrumu",
            ),
        ),
    ])

    # İşlem süreleri

    rows = [["İşlem", "Süre"]]

    for step in result.get("trace", []):

        rows.append([
            step["tool"],
            f"{step['duration_seconds']:.3f} sn",
        ])

    rows.extend([
        [
            "Model",
            f"{result.get('model_seconds', 0):.3f} sn",
        ],
        [
            "Toplam",
            f"{result.get('total_seconds', 0):.3f} sn",
        ],
    ])

    story.extend([
        p("İşlem süreleri", "heading"),
        table(rows, [100, 72]),
    ])

    # Teknik bulgular

    for tool in ("EXIF", "ELA", "FFT"):

        details = result.get("results", {}).get(tool, {})

        story.append(
            p(f"{tool} bulguları", "heading")
        )

        if details.get("success"):

            story.append(
                p(details.get("summary", "Analiz tamamlandı."))
            )

        else:

            story.append(
                p(
                    "Analiz başarısız: "
                    + str(details.get("error", "Bilinmiyor"))
                )
            )

        for key, value in details.items():

            if (
                key in ("summary", "success", "error", "exif")
                or key.endswith("_path")
            ):
                continue

            if (
                isinstance(value, (str, bool, int, float))
                and len(str(value)) <= 500
            ):
                story.append(
                    p(f"{key}: {value}", "small")
                )

    if model.get("errors"):

        story.append(
            p("Model teknik uyarıları", "heading")
        )

        for key, value in model["errors"].items():
            story.append(p(f"{key}: {value}"))

    story.extend([

        p("Sonuç ve sınırlılıklar", "heading"),

        p(
            "Model yüz manipülasyonları üzerinde eğitilmiştir. "
            "Genel yapay zekâ üretimi görselleri tespit etmek "
            "için doğrulanmamıştır."
        ),

        p(
            "EXIF, ELA ve FFT destekleyici bulgulardır; "
            "tek başlarına gerçek veya sahte görüntü kanıtı "
            "değildir."
        ),

        p(
            "Grad-CAM karar bölgelerini gösterir, "
            "manipülasyonun kesin yerini belirlemez. "
            "Birden fazla yüz varsa en büyük yüz incelenir."
        ),

        p(
            "Bu rapor araştırma amaçlıdır ve kesin adli "
            "doğrulama niteliği taşımaz. Ham EXIF alanları "
            "rapora aktarılmamıştır.",
            "small",
        ),
    ])

    # PDF oluşturma

    output = BytesIO()

    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="Deepfake Forensics Agent",
    )

    def footer(canvas, doc):

        canvas.setFont("ReportFont", 8)
        canvas.setFillColor(muted)

        canvas.drawString(
            18 * mm,
            10 * mm,
            "Deepfake Forensics Agent | Araştırma amaçlı",
        )

        canvas.drawRightString(
            192 * mm,
            10 * mm,
            f"Sayfa {doc.page}",
        )

    doc.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    return output.getvalue()
