"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import {
  animate,
  motion,
  MotionConfig,
  useInView,
  useScroll,
  useSpring,
  type HTMLMotionProps,
} from "framer-motion";

export const EASE_SMOOTH = [0.22, 1, 0.36, 1] as const;

export function ScrollProgressBar() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, {
    stiffness: 240,
    damping: 32,
    restDelta: 0.001,
  });

  return (
    <motion.div
      aria-hidden="true"
      style={{ scaleX }}
      className="fixed top-0 left-0 right-0 h-[3px] origin-left bg-gradient-to-r from-[#0D47A1] via-[#1976D2] to-[#42A5F5] z-50 pointer-events-none"
    />
  );
}

export function AppMotionProvider({ children }: { children: ReactNode }) {
  return (
    <MotionConfig reducedMotion="user">
      <ScrollProgressBar />
      {children}
    </MotionConfig>
  );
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
 * Smooth count-up number animation that resets & replays every time it scrolls into view.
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
  duration = 1.1,
  prefix = "",
  suffix = "",
  decimalSeparator = ".",
  useGrouping = false,
  className,
}: AnimatedCounterProps) {
  const ref = useRef<HTMLSpanElement | null>(null);
  const inView = useInView(ref, { once: false, amount: "some" });
  const initialStart = from !== undefined ? from : value >= 1 ? 1 : 0;
  const [display, setDisplay] = useState<number>(initialStart);

  useEffect(() => {
    if (!inView) return;

    const controls = animate(initialStart, value, {
      duration,
      ease: EASE_SMOOTH,
      onUpdate: (latest) => setDisplay(latest),
      onComplete: () => setDisplay(value),
    });
    return () => controls.stop();
  }, [inView, value, initialStart, duration]);

  const activeValue = inView ? display : initialStart;

  const formatted = (() => {
    const fixed = activeValue.toFixed(decimals);
    if (!useGrouping) {
      return decimalSeparator === "," ? fixed.replace(".", ",") : fixed;
    }
    const [intPart, decPart] = fixed.split(".");
    const grouped = Number(intPart).toLocaleString("id-ID");
    return decPart !== undefined ? `${grouped}${decimalSeparator}${decPart}` : grouped;
  })();

  return (
    <span ref={ref} className={className}>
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

/**
 * Scroll-triggered fade-in that resets whenever the element leaves the viewport (once: false).
 */
export function MotionFadeIn({
  children,
  delay = 0,
  y = 20,
  className,
  ...rest
}: FadeInProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y, scale: 0.985 }}
      whileInView={{ opacity: 1, y: 0, scale: 1 }}
      viewport={{ once: false, amount: "some" }}
      transition={{ duration: 0.48, delay, ease: EASE_SMOOTH }}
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

/**
 * Scroll-triggered staggered container that resets & replays every time you scroll back to it.
 */
export function MotionStagger({
  children,
  stagger = 0.07,
  className,
  ...rest
}: StaggerProps) {
  return (
    <motion.div
      initial="hidden"
      whileInView="visible"
      viewport={{ once: false, amount: "some" }}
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
        hidden: { opacity: 0, y: 18, scale: 0.975 },
        visible: {
          opacity: 1,
          y: 0,
          scale: 1,
          transition: { duration: 0.44, ease: EASE_SMOOTH },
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
