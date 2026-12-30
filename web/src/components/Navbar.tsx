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

export function Navbar() {
  const pathname = usePathname();
  const linkRefs = useRef<Record<string, HTMLAnchorElement | null>>({});
  const [pill, setPill] = useState<{ left: number; width: number; ready: boolean }>({
    left: 0,
    width: 0,
    ready: false,
  });

  const measurePill = () => {
    const activeEl = linkRefs.current[pathname];
    if (!activeEl) return;
    setPill({
      left: activeEl.offsetLeft,
      width: activeEl.offsetWidth,
      ready: true,
    });
  };

  useLayoutEffect(() => {
    measurePill();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname]);

  useEffect(() => {
    prefetchClinicalAnalytics();
  }, []);

  useEffect(() => {
    window.addEventListener("resize", measurePill);
    return () => window.removeEventListener("resize", measurePill);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname]);

  const activeIdx = Math.max(
    0,
    NAV_ITEMS.findIndex((item) => item.href === pathname)
  );

  return (
    <>
      {/* Sticky Top Header (Desktop + Mobile Compact) */}
      <header className="sticky top-2 sm:top-3 z-40 mb-5 sm:mb-6">
        <div className="bg-white/92 backdrop-blur-md border border-[#E2E8F0] rounded-2xl md:rounded-full px-3.5 sm:px-5 py-2.5 shadow-[0_6px_22px_rgba(15,23,42,0.06)] flex items-center justify-between gap-3">
          {/* Brand — Heart Rose icon + Medical Blue CDSS */}
          <Link href="/" className="flex items-center gap-2.5 group shrink-0">
            <motion.span
              whileHover={{ scale: 1.08, rotate: -4 }}
              whileTap={{ scale: 0.94 }}
              className="w-8 h-8 sm:w-9 sm:h-9 rounded-full bg-gradient-to-br from-[#1976D2] to-[#42A5F5] text-white inline-flex items-center justify-center shadow-[0_3px_10px_rgba(25,118,210,0.28)]"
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

          {/* Desktop Inline Navigation (lg+) — pure horizontal x/width motion (immune to scrollY) */}
          <nav
            aria-label="Navigasi Utama Desktop"
            className="hidden lg:flex items-center gap-1 relative"
          >
            {pill.ready && (
              <motion.span
                aria-hidden="true"
                initial={false}
                animate={{ x: pill.left, width: pill.width }}
                transition={{ type: "spring", stiffness: 420, damping: 34 }}
                className="absolute top-0 bottom-0 left-0 rounded-full bg-gradient-to-r from-[#1976D2] to-[#2196F3] shadow-[0_4px_12px_rgba(25,118,210,0.22)] pointer-events-none"
              />
            )}

            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = pathname === href;
              return (
                <Link
                  key={href}
                  href={href}
                  ref={(el) => {
                    linkRefs.current[href] = el;
                  }}
                  className={`relative z-10 inline-flex items-center gap-1.5 rounded-full px-3.5 py-2 text-[13px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                    active ? "text-white" : "text-[#475569] hover:text-[#0F172A]"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>

          {/* Live Model Accuracy Pill — Clinical Teal */}
          <div className="inline-flex items-center gap-1.5 bg-[#ECFDF5] text-[#065F46] border border-[#A7F3D0] rounded-full px-2.5 sm:px-3.5 py-1 text-[11px] sm:text-xs font-semibold shrink-0">
            <span className="status-dot w-2 h-2 rounded-full bg-[#10B981] inline-block shrink-0" />
            <span className="hidden xl:inline">Deteksi Dini 97,1% · 918 Rekam Medis</span>
            <span className="xl:hidden">97,1% Recall</span>
          </div>
        </div>

        {/* Tablet Navigation Row (md to lg) */}
        <nav
          aria-label="Navigasi Tablet"
          className="hidden md:flex lg:hidden flex-wrap justify-center gap-2 mt-2.5"
        >
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-semibold whitespace-nowrap transition-all ${
                  active
                    ? "bg-gradient-to-r from-[#1976D2] to-[#2196F3] text-white shadow-sm"
                    : "bg-white text-[#0F172A] border border-[#E2E8F0] hover:border-[#1976D2]"
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>
      </header>

      {/* Mobile Fixed Bottom Navigation Bar (< md) — pure horizontal slide */}
      <nav
        aria-label="Navigasi Mobile"
        className="md:hidden fixed bottom-0 inset-x-0 z-50 bg-white/95 backdrop-blur-lg border-t border-[#E2E8F0] shadow-[0_-4px_20px_rgba(15,23,42,0.08)] px-2 pt-1.5 pb-[max(0.5rem,env(safe-area-inset-bottom))]"
      >
        <div className="relative grid grid-cols-4 gap-1 max-w-md mx-auto">
          <motion.span
            aria-hidden="true"
            initial={false}
            animate={{ x: `${activeIdx * 100}%` }}
            transition={{ type: "spring", stiffness: 450, damping: 36 }}
            className="absolute top-0 bottom-0 left-0 w-1/4 px-0.5 pointer-events-none"
          >
            <span className="block w-full h-full rounded-xl bg-[#EFF6FF]/90" />
          </motion.span>

          {NAV_ITEMS.map(({ href, shortLabel, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                className={`relative z-10 flex flex-col items-center justify-center gap-0.5 rounded-xl py-1.5 px-1 text-[10.5px] font-semibold transition-colors ${
                  active ? "text-[#1976D2]" : "text-[#475569] hover:text-[#0F172A]"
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
