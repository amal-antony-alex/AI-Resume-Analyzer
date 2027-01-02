const form = document.querySelector("form");
const fileInput = document.querySelector("#resume");
const description = document.querySelector("#description");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const details = document.querySelector("#details");
const charCount = document.querySelector("#char-count");
const buttons = form.querySelectorAll("button");

function addRow(title, value) {
  const row = document.createElement("article");
  row.className = "result-item";
  const heading = document.createElement("h3");
  heading.textContent = title;
  const paragraph = document.createElement("p");
  paragraph.textContent = Array.isArray(value) ? value.join(", ") || "None detected" : value;
  row.append(heading, paragraph);
  details.append(row);
}

function render(data) {
  addRow("Resume skills detected", data.resume_skills);
  if (data.text_overlap_indicator !== undefined) {
    for (const group of ["required", "preferred"]) {
      const label = group === "required" ? "Required" : "Preferred";
      const coverage = data[group + "_coverage"];
      addRow(label + " skill coverage", coverage === null ? "Unavailable" : coverage + "%");
      addRow(label + " skills detected", data["matched_" + group]);
      addRow(label + " skills not detected", data["missing_" + group]);
      const matched = data["matched_" + group + "_alternatives"]
        .map(item => item.options.join(" or ") + " — detected " + item.matched.join(", "));
      const missing = data["missing_" + group + "_alternatives"]
        .map(options => options.join(" or ") + " — none detected");
      if (matched.length || missing.length) addRow(label + " alternatives", [...matched, ...missing]);
    }
    addRow("Wording overlap", data.text_overlap_indicator + "%");
  }
  results.hidden = false;
}

function readPdf(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function clearResults() {
  status.textContent = "";
  details.replaceChildren();
  results.hidden = true;
}

description.addEventListener("input", () => {
  charCount.textContent = `${description.value.length.toLocaleString()} / 30,000`;
});

fileInput.addEventListener("change", () => {
  const name = fileInput.files[0]?.name;
  document.querySelector(".upload-copy strong").textContent = name || "Choose your resume";
  document.querySelector(".upload-copy small").textContent = name
    ? "PDF selected · ready to analyze"
    : "PDF with selectable text · up to 3 MiB";
});

form.addEventListener("reset", clearResults);
form.addEventListener("reset", () => {
  requestAnimationFrame(() => {
    charCount.textContent = "0 / 30,000";
    document.querySelector(".upload-copy strong").textContent = "Choose your resume";
    document.querySelector(".upload-copy small").textContent = "PDF with selectable text · up to 3 MiB";
  });
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  clearResults();
  const file = fileInput.files[0];
  if (!file || file.size > 3 * 1024 * 1024) {
    status.textContent = "Choose a PDF up to 3 MiB.";
    return;
  }
  buttons.forEach(button => { button.disabled = true; });
  status.textContent = "Analyzing resume…";
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({pdf: await readPdf(file), description: description.value})
    });
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("The analysis service returned an unexpected response.");
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Analysis failed.");
    render(data);
    status.textContent = "Analysis complete.";
  } catch (error) {
    status.textContent = error.message || "Could not read the PDF.";
  } finally {
    buttons.forEach(button => { button.disabled = false; });
  }
});
