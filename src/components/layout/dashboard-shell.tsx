"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";
import {
  Brain,
  Cpu,
  Layers,
  LayoutDashboard,
  GitCompare,
  Plug,
  PanelLeftClose,
  PanelLeftOpen,
  Sun,
  Moon,
  Menu,
  X,
  ChevronRight,
  Sparkles,
  History,
  Trash2,
  GitBranch,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { useDemoHistory } from "@/lib/history-store";
import { MODELS_CONFIG } from "@/lib/models-config";
import { AsciiTreeBackground } from "./ascii-tree-background";
import { ChristmasMusicToggle } from "./christmas-music-toggle";

interface NavItem {
  label: string;
  href: string;
  icon: React.ComponentType<{ className?: string }>;
  tag?: string;
}

interface NavGroup {
  title: string;
  items: NavItem[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    title: "Tổng quan",
    items: [
      {
        label: "Dashboard",
        href: "/",
        icon: LayoutDashboard,
      },
    ],
  },
  {
    title: "Demo Mô hình",
    items: [
      {
        label: MODELS_CONFIG.svm.shortName,
        href: "/models/svm",
        icon: Cpu,
        tag: "ML",
      },
      {
        label: MODELS_CONFIG["cnn-1"].shortName,
        href: "/models/cnn-1",
        icon: Layers,
        tag: "CNN",
      },
      {
        label: MODELS_CONFIG["cnn-2"].shortName,
        href: "/models/cnn-2",
        icon: Sparkles,
        tag: "CNN",
      },
    ],
  },
  {
    title: "Phân tích & API",
    items: [
      {
        label: "Đối chiếu mô hình",
        href: "/compare",
        icon: GitCompare,
      },
      {
        label: "Tích hợp API",
        href: "/integration",
        icon: Plug,
      },
    ],
  },
];

const ROUTE_TITLES: Record<string, { section: string; title: string }> = {
  "/": { section: "Tổng quan", title: "Dashboard" },
  "/models/svm": { section: "Demo Mô hình", title: MODELS_CONFIG.svm.shortName },
  "/models/cnn-1": { section: "Demo Mô hình", title: MODELS_CONFIG["cnn-1"].shortName },
  "/models/cnn-2": { section: "Demo Mô hình", title: MODELS_CONFIG["cnn-2"].shortName },
  "/compare": { section: "Phân tích", title: "Đối chiếu mô hình" },
  "/integration": { section: "Hệ thống", title: "Tích hợp API" },
};

export function DashboardShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  const { items: historyItems, removeHistoryItem, clearHistory } =
    useDemoHistory();
  const [mounted, setMounted] = React.useState(false);
  const [collapsed, setCollapsed] = React.useState(false);
  const [mobileOpen, setMobileOpen] = React.useState(false);
  const [activeHistoryId, setActiveHistoryId] = React.useState<string | null>(
    null
  );

  React.useEffect(() => {
    setMounted(true);
  }, []);

  React.useEffect(() => {
    setMobileOpen(false);
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      setActiveHistoryId(params.get("history"));
    }
  }, [pathname, historyItems]);

  const currentRoute = ROUTE_TITLES[pathname] ?? {
    section: "NeuroScan CV",
    title: "Workspace",
  };

  const renderSidebarContent = (isCollapsed: boolean) => (
    <div className="flex h-full flex-col bg-sidebar text-sidebar-foreground">
      {/* Prominent Brand Header */}
      <div
        className={cn(
          "flex h-16 items-center border-b border-sidebar-border px-4",
          isCollapsed ? "justify-center px-2" : "gap-3"
        )}
      >
        <Link
          href="/"
          className={cn(
            "flex items-center min-w-0",
            isCollapsed ? "justify-center" : "gap-3 flex-1"
          )}
        >
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-xs">
            <Brain className="h-5.5 w-5.5" />
          </div>
          {!isCollapsed && (
            <div className="min-w-0 flex-1">
              <p className="truncate text-base font-extrabold tracking-tight text-foreground">
                NeuroScan CV
              </p>
              <p className="truncate text-xs font-semibold text-muted-foreground">
                CS231 • Brain MRI Demo
              </p>
            </div>
          )}
        </Link>
      </div>

      {/* Nav Groups + ChatGPT/Gemini-style Demo History */}
      <div className="flex-1 overflow-y-auto px-3.5 py-4 space-y-5">
        <nav className="space-y-5">
          {NAV_GROUPS.map((group) => (
            <div key={group.title} className="space-y-1">
              {!isCollapsed && (
                <p className="px-3 pb-1 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  {group.title}
                </p>
              )}
              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = pathname === item.href && !activeHistoryId;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    title={isCollapsed ? item.label : undefined}
                    className={cn(
                      "group flex items-center rounded-lg px-3 py-2.5 text-[15px] font-medium transition-colors",
                      isCollapsed ? "justify-center px-2" : "gap-3",
                      isActive
                        ? "bg-sidebar-accent text-sidebar-accent-foreground shadow-2xs"
                        : "text-muted-foreground hover:bg-sidebar-accent/70 hover:text-sidebar-accent-foreground"
                    )}
                  >
                    <Icon
                      className={cn(
                        "h-5 w-5 shrink-0 transition-colors",
                        isActive
                          ? "text-foreground"
                          : "text-muted-foreground group-hover:text-foreground"
                      )}
                    />
                    {!isCollapsed && (
                      <>
                        <span className="flex-1 truncate">{item.label}</span>
                        {item.tag && (
                          <span
                            className={cn(
                              "rounded px-2 py-0.5 text-xs font-semibold tracking-wide",
                              isActive
                                ? "bg-background text-foreground"
                                : "bg-muted text-muted-foreground"
                            )}
                          >
                            {item.tag}
                          </span>
                        )}
                      </>
                    )}
                  </Link>
                );
              })}
            </div>
          ))}
        </nav>

        {/* Demo History Section (like ChatGPT / Gemini sidebar) */}
        {!isCollapsed && (
          <div className="border-t border-sidebar-border pt-4 space-y-2">
            <div className="flex items-center justify-between px-3">
              <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                <History className="h-3.5 w-3.5" />
                Lịch sử chạy
              </span>
              {historyItems.length > 0 && (
                <button
                  type="button"
                  onClick={clearHistory}
                  className="text-xs text-muted-foreground hover:text-destructive transition-colors cursor-pointer"
                  title="Xóa toàn bộ lịch sử"
                >
                  Xóa hết
                </button>
              )}
            </div>

            {historyItems.length === 0 ? (
              <p className="px-3 py-2 text-xs text-muted-foreground/80">
                Chưa có lượt chạy nào.
              </p>
            ) : (
              <div className="space-y-1">
                {historyItems.map((item) => {
                  const isSelected = activeHistoryId === item.id;
                  const modelRoute = MODELS_CONFIG[item.modelId].route;
                  return (
                    <div
                      key={item.id}
                      className={cn(
                        "group relative flex items-center gap-2 rounded-lg px-2.5 py-2 transition-colors",
                        isSelected
                          ? "bg-sidebar-accent text-sidebar-accent-foreground"
                          : "text-muted-foreground hover:bg-sidebar-accent/60 hover:text-sidebar-accent-foreground"
                      )}
                    >
                      <Link
                        href={`${modelRoute}?history=${item.id}`}
                        onClick={() => setActiveHistoryId(item.id)}
                        className="flex min-w-0 flex-1 items-center gap-2.5"
                      >
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{
                            backgroundColor: item.dotColor,
                          }}
                        />
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-xs font-semibold text-foreground">
                            {item.title}
                          </p>
                          <p className="truncate text-[11px] text-muted-foreground">
                            {item.subtitle}
                          </p>
                        </div>
                      </Link>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          removeHistoryItem(item.id);
                        }}
                        aria-label="Xóa mục lịch sử"
                        className="opacity-0 group-hover:opacity-100 rounded p-1 text-muted-foreground hover:bg-background hover:text-destructive transition-all cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Version Footer */}
      <div className="border-t border-sidebar-border p-3">
        {!isCollapsed ? (
          <div className="flex items-center justify-between rounded-xl border border-border bg-card px-3.5 py-2.5">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-muted text-foreground">
                <GitBranch className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <p className="truncate text-xs font-bold leading-tight">
                  Phiên bản v1.0.0
                </p>
                <p className="truncate text-[11px] text-muted-foreground">
                  CS231 • Brain MRI
                </p>
              </div>
            </div>
            <span className="rounded-md border border-border bg-muted px-2 py-0.5 font-mono text-[11px] font-semibold text-foreground">
              v1.0
            </span>
          </div>
        ) : (
          <div
            title="NeuroScan CV • Phiên bản v1.0.0"
            className="mx-auto flex h-9 w-12 items-center justify-center rounded-lg border border-border bg-card font-mono text-xs font-bold text-foreground"
          >
            v1.0
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="relative flex min-h-screen w-full bg-background text-foreground">
      <AsciiTreeBackground />

      {/* Desktop Sidebar */}
      <aside
        className={cn(
          "relative z-10 hidden shrink-0 border-r border-sidebar-border transition-all duration-200 md:block",
          collapsed ? "w-[84px]" : "w-[320px]"
        )}
      >
        <div className="sticky top-0 h-screen">
          {renderSidebarContent(collapsed)}
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <div className="relative z-10 w-[300px] max-w-[85vw] border-r border-sidebar-border shadow-xl">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded-md p-1.5 text-muted-foreground hover:bg-accent hover:text-foreground"
              aria-label="Đóng menu"
            >
              <X className="h-5 w-5" />
            </button>
            {renderSidebarContent(false)}
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="relative z-10 flex min-w-0 flex-1 flex-col">
        {/* Top Header Bar */}
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-border bg-background/85 px-5 backdrop-blur-md lg:px-8">
          <div className="flex items-center gap-3">
            <Button
              variant="ghost"
              size="icon"
              className="md:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Mở menu"
            >
              <Menu className="h-5 w-5" />
            </Button>

            <Button
              variant="ghost"
              size="icon"
              className="hidden md:inline-flex"
              onClick={() => setCollapsed((c) => !c)}
              aria-label="Thu gọn sidebar"
            >
              {collapsed ? (
                <PanelLeftOpen className="h-5 w-5" />
              ) : (
                <PanelLeftClose className="h-5 w-5" />
              )}
            </Button>

            <div className="h-5 w-px bg-border" />

            {/* Breadcrumbs */}
            <div className="flex items-center gap-2 text-sm">
              <span className="hidden text-muted-foreground sm:inline">
                {currentRoute.section}
              </span>
              <ChevronRight className="hidden h-4 w-4 text-muted-foreground sm:inline" />
              <span className="font-semibold text-foreground">
                {currentRoute.title}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <ChristmasMusicToggle />

            <span className="hidden items-center gap-1.5 rounded-lg border border-border bg-muted/50 px-2.5 py-1 font-mono text-xs font-semibold text-foreground sm:inline-flex">
              <GitBranch className="h-3.5 w-3.5 text-muted-foreground" />
              v1.0.0
            </span>

            <Button
              variant="outline"
              size="icon"
              onClick={() =>
                setTheme(resolvedTheme === "dark" ? "light" : "dark")
              }
              aria-label="Chuyển giao diện sáng/tối"
            >
              {mounted && resolvedTheme === "dark" ? (
                <Sun className="h-4.5 w-4.5" />
              ) : (
                <Moon className="h-4.5 w-4.5" />
              )}
            </Button>
          </div>
        </header>

        {/* Page Content */}
        <main className="flex-1 p-5 md:p-8 lg:p-10">
          <div className="mx-auto w-full max-w-[1600px]">{children}</div>
        </main>
      </div>
    </div>
  );
}
