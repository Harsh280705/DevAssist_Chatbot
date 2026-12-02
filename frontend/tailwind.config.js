/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{vue,js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#F7F6F0",
        sidebar: "#EFEEE6",
        surface: "#FFFFFF",
        elevated: "#F2F1EA",
        primary: "#26734D",
        secondary: "#368C85",
        success: "#2F8F5B",
        warning: "#B8862F",
        danger: "#C65F52",
        text: "#20251F",
        muted: "#747A70",
        border: "#E4E2D8",
        sage: "#DCE9DF",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "monospace"],
      },
      boxShadow: {
        soft: "0 4px 24px rgba(32,37,31,0.06)",
        glow: "0 0 0 1px rgba(38,115,77,0.25)",
      },
    },
  },
  plugins: [],
}
