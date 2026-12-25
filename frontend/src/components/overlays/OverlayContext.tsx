import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { NavKey } from "../common/AppShell";

export type OverlayId = "routing" | "risk" | "teams" | "kpi" | "node-popover" | null;

interface OverlayContextValue {
  activeOverlay: OverlayId;
  navEpoch: number;
  openOverlay: (id: Exclude<OverlayId, null>) => void;
  toggleOverlay: (id: Exclude<OverlayId, null>) => void;
  closeOverlay: () => void;
}

const FALLBACK_CTX: OverlayContextValue = {
  activeOverlay: null,
  navEpoch: 0,
  openOverlay: () => {},
  toggleOverlay: () => {},
  closeOverlay: () => {},
};

const OverlayContext = createContext<OverlayContextValue>(FALLBACK_CTX);

export function OverlayProvider({
  activeNav,
  children,
}: {
  activeNav: NavKey;
  children: ReactNode;
}) {
  const [activeOverlay, setActiveOverlay] = useState<OverlayId>(null);
  const [navEpoch, setNavEpoch] = useState(0);
  const prevNavRef = useRef(activeNav);

  // Immediately clear all open overlays/popovers/dropdowns on module switch
  useEffect(() => {
    if (prevNavRef.current !== activeNav) {
      prevNavRef.current = activeNav;
      setActiveOverlay(null);
      setNavEpoch((n) => n + 1);
    }
  }, [activeNav]);

  const closeOverlay = useCallback(() => {
    setActiveOverlay(null);
  }, []);

  const openOverlay = useCallback((id: Exclude<OverlayId, null>) => {
    setActiveOverlay(id);
  }, []);

  const toggleOverlay = useCallback((id: Exclude<OverlayId, null>) => {
    setActiveOverlay((prev) => (prev === id ? null : id));
  }, []);

  // Single global Escape dismissal for whichever overlay owns focus
  useEffect(() => {
    if (!activeOverlay) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setActiveOverlay(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeOverlay]);

  const value = useMemo(
    () => ({ activeOverlay, navEpoch, openOverlay, toggleOverlay, closeOverlay }),
    [activeOverlay, navEpoch, openOverlay, toggleOverlay, closeOverlay]
  );

  return <OverlayContext.Provider value={value}>{children}</OverlayContext.Provider>;
}

export function useOverlayManager(): OverlayContextValue {
  return useContext(OverlayContext);
}
