// Builds the two-column A4 paper (paper/RB_AI_Car_Evaluation_Paper.docx) from content.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, BorderStyle, SectionType, ShadingType, HeadingLevel, Footer, PageNumber, ExternalHyperlink,
} = require("docx");
const C = require("./content.js");

const FONT = "Times New Roman";
const FIGDIR = path.join(__dirname, "..", "results", "figures");
const COL_W = 4730; // DXA width of one column

function runs(text, base = {}) {
  // parse **bold** and *italic*
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };

function makeTable(t) {
  const total = t.widths.reduce((a, b) => a + b, 0);
  const rows = t.rows.map((r, i) => new TableRow({
    tableHeader: i === 0,
    children: r.map((cell, j) => new TableCell({
      width: { size: t.widths[j], type: WidthType.DXA },
      margins: { top: 30, bottom: 30, left: 60, right: 60 },
      shading: i === 0 ? { type: ShadingType.CLEAR, color: "auto", fill: "EDEDED" } : undefined,
      borders: {
        top: i === 0 ? thin : none,
        bottom: (i === 0 || i === t.rows.length - 1) ? thin : none,
        left: none, right: none,
      },
      children: [new Paragraph({
        alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        spacing: { before: 0, after: 0 },
        children: [new TextRun({ text: cell, size: 15, font: FONT, bold: i === 0 })],
      })],
    })),
  }));
  return [
    new Paragraph({ style: "Caption", keepNext: true, children: runs(t.caption) }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: t.widths, rows }),
    new Paragraph({ spacing: { before: 0, after: 80 }, children: [] }),
  ];
}

function makeFigure(f) {
  const file = path.join(FIGDIR, f.fig);
  const buf = fs.readFileSync(file);
  // PNG size
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const widthPx = 318; // ~3.3 in at 96 dpi
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 60, after: 0 },
      children: [new ImageRun({ type: "png", data: buf,
        transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
        altText: { title: f.caption, description: f.caption, name: f.fig } })] }),
    new Paragraph({ style: "Caption", spacing: { before: 40, after: 120 }, children: runs(f.caption) }),
  ];
}

const body = [];
for (const b of C.blocks) {
  if (b.h1) body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(b.h1)] }));
  else if (b.h2) body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(b.h2)] }));
  else if (b.p) body.push(new Paragraph({ style: "Body", children: runs(b.p) }));
  else if (b.eq) body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 },
      children: [new TextRun({ text: b.eq, italics: true })] }));
  else if (b.table) body.push(...makeTable(C.tables[b.table]));
  else if (b.fig) body.push(...makeFigure(b));
}
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("References")] }));
for (const r of C.references) {
  // split off URLs so each becomes a real, clickable hyperlink
  const parts = r.split(/(https:\/\/\S+)/);
  const kids = [];
  for (const part of parts) {
    if (/^https:\/\//.test(part)) {
      kids.push(new ExternalHyperlink({ link: part,
        children: [new TextRun({ text: part, style: "Hyperlink", color: "1F4E9E", underline: {} })] }));
    } else if (part) {
      kids.push(...runs(part));
    }
  }
  body.push(new Paragraph({ style: "Ref", children: kids }));
}

const header = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
    children: [new TextRun({ text: C.title, bold: true, size: 30, font: FONT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 200 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "000000", space: 6 } },
    children: [new TextRun({ text: C.byline, size: 17, font: FONT, italics: true })] }),
];

const page = { size: { width: 11906, height: 16838 }, margin: { top: 1080, bottom: 1080, left: 1000, right: 1000 } };
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], size: 16, font: FONT })] })] });

const doc = new Document({
  title: C.title,
  creator: "Student",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Body", quickFormat: true,
        run: { font: FONT, size: 22, bold: true },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Body", quickFormat: true,
        run: { font: FONT, size: 20, bold: true, italics: true },
        paragraph: { spacing: { before: 120, after: 60 }, keepNext: true, outlineLevel: 1 } },
      { id: "Body", name: "Body", basedOn: "Normal", run: { font: FONT, size: 20 },
        paragraph: { alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 100, line: 250 } } },
      { id: "Caption", name: "Caption", basedOn: "Normal", run: { font: FONT, size: 16, italics: true },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 } } },
      { id: "Ref", name: "Reference", basedOn: "Normal", run: { font: FONT, size: 16 },
        paragraph: { alignment: AlignmentType.LEFT, spacing: { before: 0, after: 60 },
                     indent: { left: 240, hanging: 240 } } },
    ],
  },
  sections: [
    { properties: { page, type: SectionType.NEXT_PAGE, column: { count: 1 } }, footers: { default: footer }, children: header },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 446, equalWidth: true } },
      footers: { default: footer }, children: body },
  ],
});

Packer.toBuffer(doc).then((b) => {
  const out = path.join(__dirname, "RB_AI_Car_Evaluation_Paper.docx");
  fs.writeFileSync(out, b);
  console.log("wrote", out);
});
