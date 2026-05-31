import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{js,ts,jsx,tsx,mdx}", "./components/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: "#16181d",
        panel: "#f7f7f4",
        line: "#dedbd2",
        accent: "#2563eb"
      },
      boxShadow: {
        soft: "0 18px 44px rgba(31, 36, 48, 0.10)"
      }
    }
  },
  plugins: []
};

export default config;
