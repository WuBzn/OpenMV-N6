import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

// Coordinates count from the bottom of the 640 x 400 camera frame.
// Distances are horizontal ground distances in metres, along the camera's
// forward direction. The third stripe's distance assumes another 5.25 m bay.
const anchors = [
  { y: 103, distance: 2.56, basis: "derived_reference" },
  { y: 113, distance: 2.66, basis: "measured_reference" },
  { y: 242, distance: 7.71, basis: "derived_reference" },
  { y: 245, distance: 7.81, basis: "derived_reference" },
  { y: 270, distance: 12.96, basis: "assumed_third_reference" },
];

const inverseSlope = (a, b) =>
  (1 / b.distance - 1 / a.distance) / (b.y - a.y);
const nearSlope = inverseSlope(anchors[1], anchors[2]);
const farSlope = inverseSlope(anchors[3], anchors[4]);

function distanceAt(y) {
  if (y < anchors[0].y) {
    return {
      distance: 1 / (1 / anchors[0].distance + nearSlope * (y - anchors[0].y)),
      basis: "extrapolated_near",
    };
  }
  if (y > anchors.at(-1).y) {
    return {
      distance: 1 / (1 / anchors.at(-1).distance + farSlope * (y - anchors.at(-1).y)),
      basis: "extrapolated_far",
    };
  }
  const anchor = anchors.find((item) => item.y === y);
  if (anchor) return { distance: anchor.distance, basis: anchor.basis };
  const upper = anchors.findIndex((item) => item.y > y);
  const a = anchors[upper - 1];
  const b = anchors[upper];
  const inverseDistance = 1 / a.distance + inverseSlope(a, b) * (y - a.y);
  return { distance: 1 / inverseDistance, basis: "interpolated" };
}

const records = [];
for (let y = 0; y <= 399; y++) {
  const result = distanceAt(y);
  if (result.distance > 15) break;
  records.push([y, Math.round(result.distance * 100) / 100, result.basis]);
}

const builderDir = path.dirname(fileURLToPath(import.meta.url));
const outputDir = path.resolve(
  builderDir,
  "..",
  "..",
  "outputs",
  "01a1c9b8-5d21-7513-9acf-a862daa37c5c",
);
await fs.mkdir(outputDir, { recursive: true });
const baseName = "road_0002_y_to_distance_15m";
const csvPath = path.join(outputDir, `${baseName}.csv`);
const xlsxPath = path.join(outputDir, `${baseName}.xlsx`);

const headers = ["y_from_bottom_px", "estimated_horizontal_distance_m", "basis"];
const csvLines = [headers, ...records].map((row) => row.join(","));
await fs.writeFile(csvPath, `${csvLines.join("\r\n")}\r\n`, "utf8");

const workbook = Workbook.create();
const sheet = workbook.worksheets.add("Y distance");
sheet.showGridLines = false;
sheet.getRange(`A1:C${records.length + 1}`).values = [headers, ...records];
sheet.getRange("A1:C1").format = {
  fill: "#17324D",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
};
sheet.getRange(`A2:C${records.length + 1}`).format.font = {
  name: "Arial",
  size: 10,
  color: "#1D2939",
};
sheet.getRange(`A2:A${records.length + 1}`).setNumberFormat("0");
sheet.getRange(`B2:B${records.length + 1}`).setNumberFormat("0.00");
sheet.getRange("A:A").format.columnWidthPx = 132;
sheet.getRange("B:B").format.columnWidthPx = 235;
sheet.getRange("C:C").format.columnWidthPx = 190;
sheet.getRange("D:D").format.columnWidthPx = 24;
sheet.getRange("E:E").format.columnWidthPx = 175;
sheet.getRange("F:F").format.columnWidthPx = 485;
sheet.freezePanes.freezeRows(1);

sheet.getRange("E1:F1").values = [["標定與範圍", "說明"]];
sheet.getRange("E1:F1").format = {
  fill: "#17324D",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
};
sheet.getRange("E2:F10").values = [
  ["座標", "640×400；最下方 y=0，最上方 y=399"],
  ["適用", "畫面中央附近、約平坦地面的接觸點"],
  ["距離上限", "超過 15 m 的 y 不列入"],
  ["計算方法", "在標定點間對距離倒數作線性內插；兩端外推"],
  ["近線近側", "y=103，2.56 m；由 10 cm 線寬換算"],
  ["近線遠側", "y=113，2.66 m；相機到白線的實測距離"],
  ["第二線近側", "y=242，7.71 m；由 525 cm 格長換算"],
  ["第二線遠側", "y=245，7.81 m；由 525 cm 格長換算"],
  ["第三線遠側", "y=270，12.96 m；假設下一格同長，位置經人工修正"],
];
sheet.getRange("E2:F10").format.font = {
  name: "Arial",
  size: 10,
  color: "#1D2939",
};
sheet.getRange("E1:F10").format.rowHeightPx = 22;

workbook.recalculate();
for (const range of ["A1:C8", "A104:C115", "A240:C247", `A${records.length - 2}:C${records.length + 1}`]) {
  const check = await workbook.inspect({
    kind: "table",
    range: `Y distance!${range}`,
    include: "values",
    tableMaxRows: 12,
    tableMaxCols: 3,
    maxChars: 2500,
  });
  console.log(check.ndjson);
}
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 30 },
  summary: "formula error scan",
  maxChars: 1000,
});
console.log(errors.ndjson);

const preview = await workbook.render({
  sheetName: "Y distance",
  range: "A1:F18",
  scale: 1.5,
  format: "png",
});
await fs.writeFile(
  path.join(outputDir, `${baseName}_preview.png`),
  new Uint8Array(await preview.arrayBuffer()),
);

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(xlsxPath);
console.log(JSON.stringify({ csvPath, xlsxPath, count: records.length, first: records[0], last: records.at(-1) }));
