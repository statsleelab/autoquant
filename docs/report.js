const budget = document.getElementById("budget");
const label = document.getElementById("budget-value");
const curves = Array.from(document.querySelectorAll("[data-curve]"), cell => ({
  cell,
  values: cell.dataset.curve.split(",")
}));

function showBudget() {
  const queries = Number(budget.value);
  label.value = queries;
  budget.setAttribute("aria-valuetext", queries === 1 ? "1 query" : queries + " queries");
  for (const { cell, values } of curves) {
    cell.textContent = values[queries - 1];
  }
}

budget.addEventListener("input", showBudget);
showBudget();
document.getElementById("budget-controls").hidden = false;
