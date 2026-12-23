import type { Metadata } from "next";
import "./globals.css";
import { Navbar } from "@/components/Navbar";
import { Footer } from "@/components/Footer";
import { AppMotionProvider, PageTransition } from "@/components/MotionPrimitives";

export const metadata: Metadata = {
  title: "CardioCDSS — Evaluasi Risiko Jantung & Pendamping Konsultasi Dokter",
  description:
    "Alat bantu evaluasi risiko dini penyakit jantung koroner berbasis Machine Learning (SVM-RBF, 97.1% Recall) dan pendamping konsultasi dokter.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id" className="h-full antialiased">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        {/* eslint-disable-next-line @next/next/no-page-custom-font */}
        <link
          href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="min-h-full flex flex-col text-[#18221E]">
        <AppMotionProvider>
          <div className="w-full max-w-[1520px] mx-auto px-3.5 sm:px-6 lg:px-8 xl:px-10 pt-2 sm:pt-4 pb-24 md:pb-12 flex-1 flex flex-col">
            <Navbar />
            <main className="flex-1">
              <PageTransition>{children}</PageTransition>
            </main>
            <Footer />
          </div>
        </AppMotionProvider>
      </body>
    </html>
  );
}
