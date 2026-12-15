/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#050912",
          900: "#0a1120",
          800: "#111b2e",
          700: "#1a2742"
        }
      }
    }
  },
  plugins: []
};
