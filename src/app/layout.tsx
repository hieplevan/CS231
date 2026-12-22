import type { Metadata } from "next";
import { Noto_Sans } from "next/font/google";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";
import { DashboardShell } from "@/components/layout/dashboard-shell";
import { HistoryProvider } from "@/lib/history-store";

const notoSans = Noto_Sans({
  variable: "--font-noto-sans",
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "NeuroScan CV — Brain MRI Classification Demo",
  description:
    "Giao diện demo đồ án CS231 phân loại ảnh MRI não với 3 mô hình: Feature + SVM, CNN Model 1 và CNN Model 2 (hỗ trợ trích xuất HOG / HSV).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="vi"
      suppressHydrationWarning
      className={`${notoSans.variable} h-full antialiased`}
    >
      <body className="min-h-full">
        <ThemeProvider
          attribute="class"
          defaultTheme="system"
          enableSystem
          disableTransitionOnChange
        >
          <HistoryProvider>
            <DashboardShell>{children}</DashboardShell>
          </HistoryProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
