import "./globals.css";
import Navbar from "@/components/Navbar";

export const metadata = {
  title: "DeepTrace · Celebrity Deepfake Video Detection",
  description: "Detect AI-generated celebrity deepfake videos with a ResNeXt50 + LSTM model.",
  icons: { icon: "/favicon.svg" },
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap"
        />
      </head>
      <body>
        <div className="grain" aria-hidden />
        <Navbar />
        <main className="container">{children}</main>
        <footer className="footer container">
          <span>Celebrity Deepfake Video Detection System · ResNeXt50 + LSTM</span>
          <span className="mono">Nikesh Bhattarai · 00021648 · Supervisor: Er. Pratap Sapkota</span>
        </footer>
      </body>
    </html>
  );
}
