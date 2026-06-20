(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneInner = document.getElementById("dropzoneInner");
  const previewImage = document.getElementById("previewImage");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resultPlaceholder = document.getElementById("resultPlaceholder");
  const resultContent = document.getElementById("resultContent");
  const loading = document.getElementById("loading");
  const errorBox = document.getElementById("errorBox");

  const styleKo = document.getElementById("styleKo");
  const styleEn = document.getElementById("styleEn");
  const confidenceValue = document.getElementById("confidenceValue");
  const confidenceFill = document.getElementById("confidenceFill");
  const topKList = document.getElementById("topKList");
  const explanation = document.getElementById("explanation");
  const gptBadge = document.getElementById("gptBadge");

  let selectedFile = null;

  function showPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImage.src = e.target.result;
      previewImage.classList.remove("hidden");
      dropzoneInner.classList.add("hidden");
    };
    reader.readAsDataURL(file);
  }

  function setFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("이미지 파일만 업로드할 수 있습니다.");
      return;
    }
    selectedFile = file;
    showPreview(file);
    hideError();
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function hideError() {
    errorBox.classList.add("hidden");
  }

  function setLoading(isLoading) {
    loading.classList.toggle("hidden", !isLoading);
    analyzeBtn.disabled = isLoading || analyzeBtn.hasAttribute("data-model-off");
  }

  function renderMarkdownLite(text) {
    return text
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/^- (.+)$/gm, "• $1")
      .replace(/\n/g, "<br>");
  }

  function renderResult(data) {
    resultPlaceholder.classList.add("hidden");
    resultContent.classList.remove("hidden");

    styleKo.textContent = data.style_ko;
    styleEn.textContent = data.style_en;
    confidenceValue.textContent = data.confidence.toFixed(1);
    confidenceFill.style.width = `${Math.min(data.confidence, 100)}%`;

    topKList.innerHTML = data.top_k
      .map(
        (item) =>
          `<li><span>${item.style_ko || item.style} <small>(${item.style})</small></span><span>${item.confidence}%</span></li>`
      )
      .join("");

    explanation.innerHTML = renderMarkdownLite(data.explanation);
    gptBadge.textContent = data.gpt_used ? "GPT" : "로컬";
    gptBadge.classList.toggle("off", !data.gpt_used);
  }

  dropzone.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) setFile(file);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });

  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) {
      showError("먼저 이미지를 선택해주세요.");
      return;
    }

    hideError();
    setLoading(true);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("/api/analyze/", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        showError(data.error || "분석 중 오류가 발생했습니다.");
        return;
      }

      renderResult(data);
    } catch (err) {
      showError("서버와 통신할 수 없습니다. Django 서버가 실행 중인지 확인하세요.");
    } finally {
      setLoading(false);
    }
  });

  async function checkModelReady() {
    try {
      const response = await fetch("/api/health/");
      const data = await response.json();
      const statusBadge = document.getElementById("modelStatus");
      if (data.model_ready) {
        analyzeBtn.disabled = false;
        analyzeBtn.removeAttribute("data-model-off");
        if (statusBadge) {
          statusBadge.textContent = "모델 준비됨";
          statusBadge.classList.add("ready");
          statusBadge.classList.remove("pending");
        }
      } else {
        analyzeBtn.disabled = true;
        analyzeBtn.setAttribute("data-model-off", "true");
      }
    } catch (_) {
      analyzeBtn.disabled = true;
      analyzeBtn.setAttribute("data-model-off", "true");
    }
  }

  if (analyzeBtn.hasAttribute("disabled")) {
    analyzeBtn.setAttribute("data-model-off", "true");
  }
  checkModelReady();
})();
