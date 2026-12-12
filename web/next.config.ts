import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  // A static site: every page is HTML built ahead of time and the algorithms
  // run in the visitor's browser, so it can be hosted anywhere, no server.
  output: 'export',
  turbopack: {
    // The web app is its own project inside the repository.
    root: __dirname,
    rules: {
      '*.css': {
        loaders: ['@tailwindcss/turbopack'],
        as: '*.css',
      },
    },
  },
  allowedDevOrigins: ['192.168.*.*', '10.*.*.*', '172.*.*.*'],
};

export default nextConfig;
