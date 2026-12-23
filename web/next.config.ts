import type { NextConfig } from "next";

const mlApiUrl = process.env.ML_API_URL || "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async rewrites() {
    return [
      {
        source: "/api/ml/:path*",
        destination: `${mlApiUrl}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
