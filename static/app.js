async function checkNews() {
    const newsText = document.getElementById("newsInput").value;
    if (!newsText.trim()) {
        document.getElementById("result").innerText = "⚠️ Please enter news text!";
        return;
    }

    const formData = new FormData();
    formData.append("news", newsText);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });
        const data = await response.json();
        document.getElementById("result").innerText = 
            data.prediction === "REAL" ? "✅ This is REAL news!" : "❌ This is FAKE news!";
    } catch (error) {
        document.getElementById("result").innerText = "⚠️ Error checking news.";
    }
}
