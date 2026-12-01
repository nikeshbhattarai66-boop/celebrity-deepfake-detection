export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:5000").replace(/\/$/, "");

async function handle(res) {
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON body */
  }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
}

export async function getHealth() {
  return handle(await fetch(`${API_URL}/api/health`, { cache: "no-store" }));
}

export async function getHistory(limit = 50) {
  return handle(await fetch(`${API_URL}/api/history?limit=${limit}`, { cache: "no-store" }));
}

export async function getHistoryItem(id) {
  return handle(await fetch(`${API_URL}/api/history/${id}`, { cache: "no-store" }));
}

export async function deleteHistoryItem(id) {
  return handle(await fetch(`${API_URL}/api/history/${id}`, { method: "DELETE" }));
}

export async function getStats() {
  return handle(await fetch(`${API_URL}/api/stats`, { cache: "no-store" }));
}

/**
 * Upload a video with progress reporting (fetch has no upload progress, so XHR is used).
 * onProgress(fraction 0..1) is called while uploading; resolves with the prediction JSON.
 */
export function predictVideo(file, { onProgress, onUploaded } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("video", file);
    xhr.open("POST", `${API_URL}/api/predict`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    xhr.upload.onload = () => onUploaded?.();
    xhr.onerror = () => reject(new Error(`Cannot reach the detection server at ${API_URL}. Is the Flask backend running?`));
    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(new Error((data && data.error) || `Server error (${xhr.status})`));
    };
    xhr.send(form);
  });
}

export const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
