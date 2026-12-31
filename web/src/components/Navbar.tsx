"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import { Home, Activity, BarChart3, ShieldCheck, Heart } from "lucide-react";
import { prefetchClinicalAnalytics } from "@/lib/apiCache";

const NAV_ITEMS = [
  { href: "/", label: "Beranda", shortLabel: "Beranda", icon: Home },
  { href: "/cek-risiko", label: "Cek Risiko", shortLabel: "Cek Risiko", icon: Activity },
  { href: "/data-medis", label: "Data Medis", shortLabel: "Data Medis", icon: BarChart3 },
  { href: "/akurasi", label: "Akurasi AI", shortLabel: "Akurasi AI", icon: ShieldCheck },
];

interface PillBox {
  left: number;
  width: number;
  ready: boolean;
}

function TabPillGlide({
  pathname,
  size = "desktop",
}: {
  pathname: string;
  size?: "desktop" | "tablet";
}) {
  const linkRefs = useRef<Record<string, HTMLAnchorElement | null>>({});
  const [activePill, setActivePill] = useState<PillBox>({ left: 0, width: 0, ready: false });
  const [hoverPill, setHoverPill] = useState<PillBox>({ left: 0, width: 0, ready: false });

  const measureActive = () => {
    const el = linkRefs.current[pathname];
    if (!el) return;
    setActivePill({ left: el.offsetLeft, width: el.offsetWidth, ready: true });
  };

  useLayoutEffect(() => {
    measureActive();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname]);

  useEffect(() => {
    window.addEventListener("resize", measureActive);
    return () => window.removeEventListener("resize", measureActive);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname]);

  const handleHover = (href: string) => {
    const el = linkRefs.current[href];
    if (!el) return;
    setHoverPill({ left: el.offsetLeft, width: el.offsetWidth, ready: true });
  };

  const handleLeave = () => {
    setHoverPill((prev) => ({ ...prev, ready: false }));
  };

  const isDesktop = size === "desktop";

  return (
    <div
      onMouseLeave={handleLeave}
      className={`relative isolate inline-flex items-center gap-0.5 rounded-full bg-[#F1F5F9]/90 border border-[#E2E8F0] p-1 shadow-[inset_0_1px_2px_rgba(15,23,42,0.04)]`}
    >
      {/* Layer 1: Hover Glide Pill (soft Coolors Ice Blue) */}
      <motion.span
        aria-hidden="true"
        initial={false}
        animate={{
          x: hoverPill.left,
          width: hoverPill.width,
          opacity: hoverPill.ready ? 1 : 0,
        }}
        transition={{
          x: { type: "spring", stiffness: 520, damping: 38 },
          width: { type: "spring", stiffness: 520, damping: 38 },
          opacity: { duration: 0.16 },
        }}
        className="absolute top-1 bottom-1 left-0 rounded-full bg-[#E3F2FD] border border-[#BBDEFB]/80 pointer-events-none z-0"
      />

      {/* Layer 2: Active Glide Pill (Coolors Royal Blue Gradient) */}
      {activePill.ready && (
        <motion.span
          aria-hidden="true"
          initial={false}
          animate={{ x: activePill.left, width: activePill.width }}
          transition={{ type: "spring", stiffness: 440, damping: 34 }}
          className="absolute top-1 bottom-1 left-0 rounded-full bg-gradient-to-r from-[#1565C0] via-[#1976D2] to-[#2196F3] shadow-[0_4px_14px_rgba(25,118,210,0.34),inset_0_1px_0_rgba(255,255,255,0.28)] pointer-events-none z-10"
        />
      )}

      {/* Menu Links */}
      {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
        const active = pathname === href;
        return (
          <Link
            key={href}
            href={href}
            ref={(el) => {
              linkRefs.current[href] = el;
            }}
            onMouseEnter={() => handleHover(href)}
            onFocus={() => handleHover(href)}
            className={`relative z-20 inline-flex items-center gap-1.5 rounded-full whitespace-nowrap font-semibold transition-colors duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1976D2]/40 ${
              isDesktop ? "px-3.5 py-1.5 text-[13px]" : "px-3 py-1.5 text-xs"
            } ${active ? "text-white" : "text-[#475569] hover:text-[#0D47A1]"}`}
          >
            <Icon className="w-3.5 h-3.5 shrink-0" />
            <span>{label}</span>
          </Link>
        );
      })}
    </div>
  );
}

export function Navbar() {
  const pathname = usePathname();

  useEffect(() => {
    prefetchClinicalAnalytics();
  }, []);

  const activeIdx = Math.max(
    0,
    NAV_ITEMS.findIndex((item) => item.href === pathname)
  );

  return (
    <>
      {/* Sticky Top Header (Desktop + Mobile Compact) */}
      <header className="sticky top-2 sm:top-3 z-40 mb-5 sm:mb-6">
        <div className="bg-white/92 backdrop-blur-md border border-[#E2E8F0] rounded-2xl md:rounded-full px-3.5 sm:px-5 py-2 shadow-[0_6px_22px_rgba(15,23,42,0.06)] flex items-center justify-between gap-3">
          {/* Brand */}
          <Link href="/" className="flex items-center gap-2.5 group shrink-0">
            <motion.span
              whileHover={{ scale: 1.08, rotate: -4 }}
              whileTap={{ scale: 0.94 }}
              className="w-8 h-8 sm:w-9 sm:h-9 rounded-full bg-gradient-to-br from-[#1565C0] to-[#2196F3] text-white inline-flex items-center justify-center shadow-[0_3px_10px_rgba(25,118,210,0.28)]"
            >
              <Heart className="w-4 h-4 fill-current" />
            </motion.span>
            <div className="leading-tight">
              <span className="font-display font-bold text-lg sm:text-xl tracking-tight text-[#0F172A] block">
                Cardio<span className="text-[#1976D2]">CDSS</span>
              </span>
              <span className="text-[10px] text-[#475569] font-medium block sm:hidden">
                Evaluasi Risiko Jantung
              </span>
            </div>
          </Link>

          {/* Desktop TabPillGlide Navigation (lg+) */}
          <nav aria-label="Navigasi Utama Desktop" className="hidden lg:flex items-center">
            <TabPillGlide pathname={pathname} size="desktop" />
          </nav>

          {/* Live Model Accuracy Pill */}
          <div className="inline-flex items-center gap-1.5 bg-[#ECFDF5] text-[#065F46] border border-[#A7F3D0] rounded-full px-2.5 sm:px-3.5 py-1 text-[11px] sm:text-xs font-semibold shrink-0">
            <span className="status-dot w-2 h-2 rounded-full bg-[#10B981] inline-block shrink-0" />
            <span className="hidden xl:inline">Deteksi Dini 97,1% · 918 Rekam Medis</span>
            <span className="xl:hidden">97,1% Recall</span>
          </div>
        </div>

        {/* Tablet TabPillGlide Navigation Row (md to lg) */}
        <nav
          aria-label="Navigasi Tablet"
          className="hidden md:flex lg:hidden justify-center mt-2.5"
        >
          <TabPillGlide pathname={pathname} size="tablet" />
        </nav>
      </header>

      {/* Mobile Fixed Bottom Navigation Bar (< md) with TabPillGlide */}
      <nav
        aria-label="Navigasi Mobile"
        className="md:hidden fixed bottom-0 inset-x-0 z-50 bg-white/95 backdrop-blur-lg border-t border-[#E2E8F0] shadow-[0_-4px_20px_rgba(15,23,42,0.08)] px-2 pt-1.5 pb-[max(0.5rem,env(safe-area-inset-bottom))]"
      >
        <div className="relative grid grid-cols-4 gap-1 max-w-md mx-auto">
          <motion.span
            aria-hidden="true"
            initial={false}
            animate={{ x: `${activeIdx * 100}%` }}
            transition={{ type: "spring", stiffness: 450, damping: 35 }}
            className="absolute top-0 bottom-0 left-0 w-1/4 px-0.5 pointer-events-none"
          >
            <span className="relative block w-full h-full rounded-xl bg-[#E3F2FD] border border-[#BBDEFB]/80">
              <span className="absolute -top-[1px] left-1/2 -translate-x-1/2 w-7 h-[2.5px] rounded-full bg-[#1976D2]" />
            </span>
          </motion.span>

          {NAV_ITEMS.map(({ href, shortLabel, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                className={`relative z-10 flex flex-col items-center justify-center gap-0.5 rounded-xl py-1.5 px-1 text-[10.5px] font-semibold transition-colors ${
                  active ? "text-[#1565C0]" : "text-[#475569] hover:text-[#0F172A]"
                }`}
              >
                <Icon className={`w-4.5 h-4.5 ${active ? "stroke-[2.3]" : "stroke-[1.9]"}`} />
                <span className="truncate">{shortLabel}</span>
              </Link>
            );
          })}
        </div>
      </nav>
    </>
  );
}
