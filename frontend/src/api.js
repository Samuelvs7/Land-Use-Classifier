// All API calls go through here.
// In development Vite proxies /api to Flask; in production Flask serves both,
// so the default base is the same origin. Set VITE_API_BASE to point elsewhere.
export const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '');

export const resultImageUrl = (subdir, file) =>
  `${API_BASE}/api/results/${subdir}/${encodeURIComponent(file)}`;

export const datasetImageUrl = (className, index) =>
  `${API_BASE}/api/dataset/${encodeURIComponent(className)}/${index}`;

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function parse(response) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    // Non-JSON body (e.g. proxy error page)
  }
  return body;
}

export async function getJson(path, { signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { signal });
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw new ApiError('Cannot reach the AeroClassify server.', 0);
  }
  const body = await parse(response);
  // /api/health answers 503 with a valid body when no models are loaded.
  if (body && (response.ok || path === '/api/health')) return body;
  throw new ApiError(body?.error || `Request failed (${response.status}).`, response.status);
}

/**
 * Upload an image for classification. Uses XHR so upload progress can be shown.
 * Returns { promise, abort }.
 */
export function predict({ file, model, gradcam, onUploadProgress }) {
  const xhr = new XMLHttpRequest();
  const promise = new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    if (model) form.append('model', model);
    form.append('gradcam', gradcam ? 'true' : 'false');

    xhr.open('POST', `${API_BASE}/api/predict`);
    xhr.responseType = 'json';
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onUploadProgress) onUploadProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      const body = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300 && body?.success) resolve(body);
      else if (xhr.status === 413) reject(new ApiError(body?.error || 'File too large.', 413));
      else reject(new ApiError(body?.error || `Classification failed (${xhr.status}).`, xhr.status));
    };
    xhr.onerror = () => reject(new ApiError('Cannot reach the AeroClassify server.', 0));
    xhr.onabort = () => reject(new ApiError('Request cancelled.', -1));
    xhr.send(form);
  });
  return { promise, abort: () => xhr.abort() };
}
