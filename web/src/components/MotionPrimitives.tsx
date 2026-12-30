"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import { animate, motion, MotionConfig, type HTMLMotionProps } from "framer-motion";

export const EASE_SMOOTH = [0.22, 1, 0.36, 1] as const;

export function AppMotionProvider({ children }: { children: ReactNode }) {
  return <MotionConfig reducedMotion="user">{children}</MotionConfig>;
}

/**
 * Wraps page content with a transform-free opacity fade keyed by pathname,
 * avoiding layout shifts or Recharts/sticky glitches during route changes.
 */
export function PageTransition({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  return (
    <motion.div
      key={pathname}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.22, ease: EASE_SMOOTH }}
    >
      {children}
    </motion.div>
  );
}

/**
 * Smooth count-up number animation (starts from 1 on initial mount and animates to target value).
 */
interface AnimatedCounterProps {
  value: number;
  from?: number;
  decimals?: number;
  duration?: number;
  prefix?: string;
  suffix?: string;
  decimalSeparator?: "." | ",";
  useGrouping?: boolean;
  className?: string;
}

export function AnimatedCounter({
  value,
  from,
  decimals = 0,
  duration = 1.15,
  prefix = "",
  suffix = "",
  decimalSeparator = ".",
  useGrouping = false,
  className,
}: AnimatedCounterProps) {
  const initialStart = from !== undefined ? from : value >= 1 ? 1 : 0;
  const prevRef = useRef<number>(initialStart);
  const [display, setDisplay] = useState<number>(initialStart);

  useEffect(() => {
    const startVal = prevRef.current;
    const controls = animate(startVal, value, {
      duration,
      ease: EASE_SMOOTH,
      onUpdate: (latest) => setDisplay(latest),
      onComplete: () => {
        prevRef.current = value;
        setDisplay(value);
      },
    });
    return () => controls.stop();
  }, [value, duration]);

  const formatted = (() => {
    const fixed = display.toFixed(decimals);
    if (!useGrouping) {
      return decimalSeparator === "," ? fixed.replace(".", ",") : fixed;
    }
    const [intPart, decPart] = fixed.split(".");
    const grouped = Number(intPart).toLocaleString("id-ID");
    return decPart !== undefined ? `${grouped}${decimalSeparator}${decPart}` : grouped;
  })();

  return (
    <span className={className}>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
}

/**
 * Gentle floating motion for hero cards, badges, or decorative icons.
 */
interface MotionFloatProps extends HTMLMotionProps<"div"> {
  children: ReactNode;
  distance?: number;
  duration?: number;
}

export function MotionFloat({
  children,
  distance = 7,
  duration = 4.6,
  className,
  ...rest
}: MotionFloatProps) {
  return (
    <motion.div
      animate={{ y: [0, -distance, 0] }}
      transition={{
        duration,
        repeat: Infinity,
        ease: "easeInOut",
      }}
      className={className}
      {...rest}
    >
      {children}
    </motion.div>
  );
}

interface FadeInProps extends HTMLMotionProps<"div"> {
  children: ReactNode;
  delay?: number;
  y?: number;
}

export function MotionFadeIn({
  children,
  delay = 0,
  y = 14,
  className,
  ...rest
}: FadeInProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.42, delay, ease: EASE_SMOOTH }}
      className={className}
      {...rest}
    >
      {children}
    </motion.div>
  );
}

interface StaggerProps extends HTMLMotionProps<"div"> {
  children: ReactNode;
  stagger?: number;
}

export function MotionStagger({
  children,
  stagger = 0.06,
  className,
  ...rest
}: StaggerProps) {
  return (
    <motion.div
      initial="hidden"
      animate="visible"
      variants={{
        hidden: {},
        visible: {
          transition: { staggerChildren: stagger },
        },
      }}
      className={className}
      {...rest}
    >
      {children}
    </motion.div>
  );
}

export function MotionItem({
  children,
  className,
  ...rest
}: HTMLMotionProps<"div"> & { children: ReactNode }) {
  return (
    <motion.div
      variants={{
        hidden: { opacity: 0, y: 12, scale: 0.985 },
        visible: {
          opacity: 1,
          y: 0,
          scale: 1,
          transition: { duration: 0.38, ease: EASE_SMOOTH },
        },
      }}
      className={className}
      {...rest}
    >
      {children}
    </motion.div>
  );
}

export function MotionHoverCard({
  children,
  className,
  ...rest
}: HTMLMotionProps<"div"> & { children: ReactNode }) {
  return (
    <motion.div
      whileHover={{ y: -3, transition: { duration: 0.2, ease: EASE_SMOOTH } }}
      className={className}
      {...rest}
    >
      {children}
    </motion.div>
  );
}
