// ---------- Example houses (buttons) ----------
const EXAMPLES = [
  {
    name: "Small starter home",
    values: { area: 900, bedrooms: 2, bathrooms: 1, age: 60, quality: 4,
              basement_area: 800, garage_cars: 1, lot_area: 6000, neighborhood: "OldTown" }
  },
  {
    name: "Average family home",
    values: { area: 1500, bedrooms: 3, bathrooms: 2, age: 30, quality: 6,
              basement_area: 1000, garage_cars: 2, lot_area: 9500, neighborhood: "NAmes" }
  },
  {
    name: "Newer comfortable home",
    values: { area: 1800, bedrooms: 3, bathrooms: 2, age: 10, quality: 7,
              basement_area: 900, garage_cars: 2, lot_area: 8500, neighborhood: "CollgCr" }
  },
  {
    name: "Large luxury house",
    values: { area: 2800, bedrooms: 4, bathrooms: 3, age: 3, quality: 9,
              basement_area: 1500, garage_cars: 3, lot_area: 12000, neighborhood: "NridgHt" }
  }
];

// Friendly names for the neighborhood codes
const NEIGHBORHOOD_NAMES = {
  Blmngtn: "Bloomington Heights", Blueste: "Bluestem", BrDale: "Briardale",
  BrkSide: "Brookside", ClearCr: "Clear Creek", CollgCr: "College Creek",
  Crawfor: "Crawford", Edwards: "Edwards", Gilbert: "Gilbert",
  IDOTRR: "Iowa DOT and Rail Road", MeadowV: "Meadow Village", Mitchel: "Mitchell",
  NAmes: "North Ames", NoRidge: "Northridge", NPkVill: "Northpark Villa",
  NridgHt: "Northridge Heights", NWAmes: "Northwest Ames", OldTown: "Old Town",
  SWISU: "South and West of Iowa State", Sawyer: "Sawyer", SawyerW: "Sawyer West",
  Somerst: "Somerset", StoneBr: "Stone Brook", Timber: "Timberland", Veenker: "Veenker"
};

const FIELD_NAMES = ["area", "bedrooms", "bathrooms", "age", "quality",
                     "basement_area", "garage_cars", "lot_area", "neighborhood"];


// ---------- Small helpers ----------
function $(id) {
  return document.getElementById(id);
}

function formatMoney(number) {
  return "$" + Math.round(number).toLocaleString("en-US");
}

function roundToThousand(number) {
  return Math.round(number / 1000) * 1000;
}

// Turn an error from the server into a readable message
function errorText(data, status) {
  const detail = data && data.detail;

  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    return detail.map(function (item) {
      const field = item.loc[item.loc.length - 1];
      const message = String(item.msg).replace("Value error, ", "");
      if (field === "body") {
        return message;   // error about the whole house, not one field
      }
      return field + ": " + message;
    }).join("\n");
  }
  if (detail && detail.errors) {
    const lines = detail.errors.map(function (e) {
      return "Row " + e.row + ": " + e.error;
    });
    return detail.message + "\n" + lines.join("\n");
  }
  return "Something went wrong (error " + status + ").";
}

// Call the API and return the JSON. Throws an Error with a readable message.
async function callApi(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error("Cannot reach the server. Please try again.");
  }

  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    // the reply was not JSON
  }

  if (!response.ok) {
    throw new Error(errorText(data, response.status));
  }
  return data;
}

function showError(box, message) {
  box.innerHTML = "";
  const div = document.createElement("div");
  div.className = "error-box";
  div.textContent = message;
  box.appendChild(div);
}


// ---------- Tabs ----------
function showTab(name) {
  const isOne = name === "one";
  $("section-one").classList.toggle("hidden", !isOne);
  $("section-many").classList.toggle("hidden", isOne);
  $("tab-one").classList.toggle("active", isOne);
  $("tab-many").classList.toggle("active", !isOne);
}

$("tab-one").addEventListener("click", function () { showTab("one"); });
$("tab-many").addEventListener("click", function () { showTab("many"); });


// ---------- One house ----------
function fillForm(values) {
  for (const name in values) {
    $(name).value = values[name];
  }
}

function getFormValues() {
  const values = {};
  for (const name of FIELD_NAMES) {
    const text = $(name).value;
    values[name] = (name === "neighborhood") ? text : Number(text);
  }
  return values;
}

function showPrice(data) {
  const box = $("result");
  box.innerHTML = "";

  const wrapper = document.createElement("div");
  wrapper.className = "price-box";

  const label = document.createElement("div");
  label.textContent = "Estimated price";

  const price = document.createElement("div");
  price.className = "price";
  price.textContent = "about " + formatMoney(roundToThousand(data.predicted_price_usd));

  const range = document.createElement("div");
  range.textContent = "Likely range: " +
    formatMoney(roundToThousand(data.typical_range_usd[0])) + " to " +
    formatMoney(roundToThousand(data.typical_range_usd[1]));

  wrapper.append(label, price, range);

  for (const warning of data.warnings) {
    const p = document.createElement("p");
    p.className = "warning";
    p.textContent = "Note: " + warning;
    wrapper.appendChild(p);
  }

  box.appendChild(wrapper);
}

async function predictOne() {
  try {
    const data = await callApi("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getFormValues())
    });
    showPrice(data);
  } catch (error) {
    showError($("result"), error.message);
  }
}

$("house-form").addEventListener("submit", function (event) {
  event.preventDefault();
  predictOne();
});

// Create one button for each example
function makeExampleButtons() {
  for (const example of EXAMPLES) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example-button";
    button.textContent = example.name;
    button.addEventListener("click", function () {
      fillForm(example.values);
      predictOne();
    });
    $("examples").appendChild(button);
  }
}


// ---------- Many houses (CSV) ----------
function showTable(data) {
  const box = $("csv-result");
  box.innerHTML = "";

  const title = document.createElement("p");
  title.textContent = data.count + " houses predicted:";
  box.appendChild(title);

  const table = document.createElement("table");
  const headerRow = table.insertRow();
  const headings = ["Area", "Bedrooms", "Bathrooms", "Age", "Quality", "Neighborhood", "Estimated price"];
  for (const text of headings) {
    const th = document.createElement("th");
    th.textContent = text;
    headerRow.appendChild(th);
  }

  for (const item of data.results) {
    const f = item.features;
    const row = table.insertRow();
    const cells = [f.area, f.bedrooms, f.bathrooms, f.age, f.quality,
                   f.neighborhood, formatMoney(item.predicted_price_usd)];
    for (const value of cells) {
      row.insertCell().textContent = value;
    }
  }

  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  wrap.appendChild(table);
  box.appendChild(wrap);
}

async function predictCsv() {
  const file = $("csv-file").files[0];
  if (!file) {
    showError($("csv-result"), "Please choose a CSV file first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  try {
    const data = await callApi("/predict/csv", { method: "POST", body: formData });
    showTable(data);
  } catch (error) {
    showError($("csv-result"), error.message);
  }
}

$("csv-button").addEventListener("click", predictCsv);


// ---------- Page start: load model info ----------
async function loadInfo() {
  try {
    const info = await callApi("/metadata");

    // neighborhood dropdown
    for (const code of info.neighborhoods) {
      const option = document.createElement("option");
      option.value = code;
      const name = NEIGHBORHOOD_NAMES[code];
      option.textContent = name ? name + " (" + code + ")" : code;
      $("neighborhood").appendChild(option);
    }

    // CSV column names
    $("columns").textContent = info.features.join(", ");

    // accuracy text
    const m = info.metrics;
    $("accuracy").textContent =
      "On houses it had never seen, the typical error is about " + m.median_pct_error.toFixed(1) +
      "% (average miss " + formatMoney(m.mae) + "). R² score: " + m.r2.toFixed(2) + ".";

    // start with the second example so the page shows a result right away
    fillForm(EXAMPLES[1].values);
    predictOne();
  } catch (error) {
    showError($("result"), error.message);
    $("accuracy").textContent = "Not available.";
  }
}

makeExampleButtons();
loadInfo();