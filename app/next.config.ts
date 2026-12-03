import type { NextConfig } from "next";

// The browser talks to /api/*; Next.js forwards it to the FastAPI service. One origin for the phone,
// no CORS setup, and the API address stays a server-side setting.
const API_URL = (process.env.API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  experimental: {
    // Next.js buffers every request it proxies, 10 MB by default: bigger PDF uploads hung for 30 s and then
    // failed (fix/upload-size-proxy). The API takes up to MAX_UPLOAD_MB = 30 MB; 32 MB leaves room for the
    // multipart wrapping.
    proxyClientMaxBodySize: "32mb",
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  // basic browser hardening for the beta (a strict CSP would need a nonce for the theme script)
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "DENY" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
        ],
      },
    ];
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/:path*` }];
  },
};

export default nextConfig;
