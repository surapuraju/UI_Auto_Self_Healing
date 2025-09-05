#-------------------------------------------------------------------------------
# Name:        Self-Healing UI Automation
# Purpose:     Self-Healing UI Automation
#
# Author:      Raju Surapuraju
#
# Created:     04-Sep-2025
# Copyright:   (c) Raju Surapuraju 2025
# Licence:     Raju Surapuraju
#-------------------------------------------------------------------------------

"""
Self-Healing UI Automation Framework (Python + Selenium + PostgreSQL)
-------------------------------------------------------------------

What this provides
- Postgres-backed locator store with versioning & history
- Self-healing driver that retries with alternates and heuristic candidates
- Runtime DB updates when a better locator is found
- Pluggable healing strategies and confidence scoring

Quick start
1) Install deps: pip install selenium psycopg2-binary SQLAlchemy
2) Set env vars (or edit DB URL below):
   export SH_DB_URL=postgresql+psycopg2://user:pass@localhost:5432/automation
3) Create tables: python self_healing.py --init-db
4) Seed a locator: python self_healing.py --seed-example
5) Run sample: python self_healing.py --demo

Tables (DDL)
- ui_objects: current and alternate locators per logical object
- ui_object_history: immutable history of changes
- ui_sessions: per-run audit trail

"""
from __future__ import annotations
import os
import sys
import time
import json
import typing as t
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher

from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, DateTime, Float, Text, ForeignKey, Index
)
from sqlalchemy.orm import declarative_base, sessionmaker, Mapped, mapped_column, relationship
from sqlalchemy.exc import SQLAlchemyError

from selenium.webdriver.remote.webdriver import WebDriver
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.common.by import By
from selenium.common.exceptions import NoSuchElementException, StaleElementReferenceException
from selenium import webdriver

Base = declarative_base()

# -----------------------
# DB MODELS
# -----------------------
class UiObject(Base):
    __tablename__ = "ui_objects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    app: Mapped[str] = mapped_column(String(120), index=True)
    page: Mapped[str] = mapped_column(String(200), index=True)
    name: Mapped[str] = mapped_column(String(200), index=True)  # logical object key

    # locator
    strategy: Mapped[str] = mapped_column(String(40))  # id, xpath, css, name, link_text, etc.
    locator: Mapped[str] = mapped_column(Text)

    is_primary: Mapped[bool] = mapped_column(Boolean, default=True)
    priority: Mapped[int] = mapped_column(Integer, default=100)  # lower = preferred

    confidence: Mapped[float] = mapped_column(Float, default=0.90)  # 0..1
    stability: Mapped[float] = mapped_column(Float, default=0.0)    # running success ratio

    version: Mapped[int] = mapped_column(Integer, default=1)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_failed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)  # e.g., {"tag":"input","text":"Sign in"}

    histories: Mapped[list[UiObjectHistory]] = relationship("UiObjectHistory", back_populates="ui_object", cascade="all, delete-orphan")

    __table_args__ = (
        Index("uq_object_key", "app", "page", "name", "strategy", "locator", unique=True),
        Index("ix_lookup_primary", "app", "page", "name", "is_primary", "priority"),
    )

class UiObjectHistory(Base):
    __tablename__ = "ui_object_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ui_object_id: Mapped[int] = mapped_column(ForeignKey("ui_objects.id"))
    app: Mapped[str] = mapped_column(String(120))
    page: Mapped[str] = mapped_column(String(200))
    name: Mapped[str] = mapped_column(String(200))
    strategy: Mapped[str] = mapped_column(String(40))
    locator: Mapped[str] = mapped_column(Text)
    event: Mapped[str] = mapped_column(String(50))  # created|promoted|demoted|failed|healed
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    ui_object: Mapped[UiObject] = relationship("UiObject", back_populates="histories")

class UiSession(Base):
    __tablename__ = "ui_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    stats_json: Mapped[str | None] = mapped_column(Text, nullable=True)

# -----------------------
# DB UTILS
# -----------------------
@dataclass
class DbConfig:
    url: str


def get_db_url() -> str:
    return os.getenv("SH_DB_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/automation")


def make_session_factory() -> sessionmaker:
    engine = create_engine(get_db_url(), pool_pre_ping=True, future=True)
    return sessionmaker(bind=engine, expire_on_commit=False)


# -----------------------
# LOCATOR REPOSITORY
# -----------------------
class LocatorRepo:
    def __init__(self, session_factory: sessionmaker):
        self.sf = session_factory

    def get_candidates(self, app: str, page: str, name: str) -> list[UiObject]:
        with self.sf() as s:
            q = (
                s.query(UiObject)
                .filter(UiObject.app==app, UiObject.page==page, UiObject.name==name)
                .order_by(UiObject.is_primary.desc(), UiObject.priority.asc(), UiObject.confidence.desc())
            )
            return list(q.all())

    def record_event(self, o: UiObject, event: str, notes: str = "", confidence: float | None = None):
        with self.sf() as s:
            try:
                if isinstance(o, int):
                    obj = s.get(UiObject, o)
                else:
                    obj = s.merge(o)
                if not obj:
                    return
                h = UiObjectHistory(
                    ui_object_id=obj.id, app=obj.app, page=obj.page, name=obj.name,
                    strategy=obj.strategy, locator=obj.locator, event=event,
                    confidence=confidence if confidence is not None else obj.confidence,
                    notes=notes,
                )
                obj.last_seen_at = datetime.utcnow() if event in ("created","promoted","healed","used") else obj.last_seen_at
                if event == "failed":
                    obj.last_failed_at = datetime.utcnow()
                s.add(h)
                s.commit()
            except SQLAlchemyError as e:
                s.rollback()
                print(f"[DB] record_event error: {e}")

    def promote(self, chosen: UiObject, demote_rest: list[UiObject], new_conf: float):
        with self.sf() as s:
            try:
                chosen_db = s.merge(chosen)
                others = [s.merge(o) for o in demote_rest]
                # demote others
                for o in others:
                    o.is_primary = False
                    o.priority = max(o.priority, (chosen_db.priority or 100) + 10)
                # promote chosen
                chosen_db.is_primary = True
                chosen_db.priority = 10
                chosen_db.confidence = max(new_conf, chosen_db.confidence or 0)
                chosen_db.last_seen_at = datetime.utcnow()
                # history
                s.add(UiObjectHistory(
                    ui_object_id=chosen_db.id, app=chosen_db.app, page=chosen_db.page, name=chosen_db.name,
                    strategy=chosen_db.strategy, locator=chosen_db.locator, event="promoted", confidence=chosen_db.confidence,
                    notes="Promoted to primary via self-heal"
                ))
                for o in others:
                    s.add(UiObjectHistory(
                        ui_object_id=o.id, app=o.app, page=o.page, name=o.name,
                        strategy=o.strategy, locator=o.locator, event="demoted", confidence=o.confidence,
                        notes="Demoted after heal"
                    ))
                s.commit()
            except SQLAlchemyError as e:
                s.rollback()
                print(f"[DB] promote error: {e}")

    def upsert_alternate(self, app: str, page: str, name: str, strategy: str, locator: str, confidence: float, meta: dict | None = None) -> UiObject:
        with self.sf() as s:
            # try find existing
            obj = (
                s.query(UiObject)
                .filter(
                    UiObject.app==app, UiObject.page==page, UiObject.name==name,
                    UiObject.strategy==strategy, UiObject.locator==locator
                ).one_or_none()
            )
            if obj:
                obj.confidence = max(obj.confidence or 0.0, confidence)
                obj.last_seen_at = datetime.utcnow()
            else:
                obj = UiObject(
                    app=app, page=page, name=name, strategy=strategy, locator=locator,
                    is_primary=False, priority=50, confidence=confidence, version=1,
                    metadata_json=json.dumps(meta or {})
                )
                s.add(obj)
                s.flush()
                s.add(UiObjectHistory(
                    ui_object_id=obj.id, app=app, page=page, name=name, strategy=strategy, locator=locator,
                    event="created", confidence=confidence, notes="Heuristic candidate discovered"
                ))
            s.commit()
            return obj

# -----------------------
# HEALER
# -----------------------
@dataclass
class LogicalObject:
    app: str
    page: str
    name: str


class Healer:
    """Generates fallback candidates and chooses the best that actually finds an element."""
    def __init__(self, driver: WebDriver, repo: LocatorRepo):
        self.driver = driver
        self.repo = repo

    def _score_text_similarity(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        return SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()

    def try_find(self, strategy: str, locator: str) -> WebElement | None:
        by_map = {
            "id": By.ID,
            "xpath": By.XPATH,
            "css": By.CSS_SELECTOR,
            "name": By.NAME,
            "link_text": By.LINK_TEXT,
            "partial_link_text": By.PARTIAL_LINK_TEXT,
            "tag": By.TAG_NAME,
            "class": By.CLASS_NAME,
        }
        by = by_map.get(strategy)
        if not by:
            return None
        try:
            return self.driver.find_element(by, locator)
        except (NoSuchElementException, StaleElementReferenceException):
            return None

    def generate_heuristics(self, meta: dict[str, t.Any]) -> list[tuple[str, str, float, dict]]:
        """
        Produce (strategy, locator, confidence, new_meta) candidates using common patterns.
        meta can include: tag, id, name, text, placeholder, aria_label, classes, data_attrs, previous_xpath
        """
        tag = (meta.get("tag") or "").lower()
        text = meta.get("text")
        idv = meta.get("id")
        namev = meta.get("name")
        placeholder = meta.get("placeholder")
        aria_label = meta.get("aria_label")
        classes = meta.get("classes") or []
        data_attrs = meta.get("data_attrs") or {}
        prev_xpath = meta.get("previous_xpath")

        cands: list[tuple[str, str, float, dict]] = []

        # 1) id contains
        if idv and len(idv) >= 4:
            cands.append(("css", f"[id*='{idv}']", 0.70, {"hint":"id_contains","tag":tag}))
        # 2) name contains
        if namev and len(namev) >= 3:
            cands.append(("css", f"[name*='{namev}']", 0.65, {"hint":"name_contains","tag":tag}))
        # 3) placeholder / aria-label
        if placeholder:
            cands.append(("xpath", f"//*[contains(@placeholder, '{placeholder}')]", 0.72, {"hint":"placeholder"}))
        if aria_label:
            cands.append(("xpath", f"//*[contains(@aria-label, '{aria_label}')]", 0.70, {"hint":"aria_label"}))
        # 4) text based
        if text and len(text) >= 2:
            cands.append(("xpath", f"//*[normalize-space(text())='{text.strip()}']", 0.80, {"hint":"exact_text"}))
            cands.append(("xpath", f"//*[contains(normalize-space(text()), '{text.strip()}')]", 0.72, {"hint":"partial_text"}))
        # 5) tag + class fuzzy
        for cls in classes[:3]:
            cands.append(("css", f"{tag or '*'}.{cls}", 0.55, {"hint":"tag_class","class":cls}))
        # 6) data-* attributes
        for k, v in list(data_attrs.items())[:3]:
            cands.append(("css", f"[{k}*='{v}']", 0.60, {"hint":"data_attr","key":k}))
        # 7) previous xpath anchors (strip indexes)
        if prev_xpath and "//" in prev_xpath:
            simple = prev_xpath.replace("[1]", "").replace("[last()]", "")
            parts = simple.split("/")
            if len(parts) > 3:
                cands.append(("xpath", "//" + "/".join(parts[-3:]), 0.50, {"hint":"trimmed_xpath"}))
        return cands

    def heal(self, logical: LogicalObject, candidates: list[UiObject]) -> WebElement:
        # 1) Try stored alternates first
        for obj in candidates:
            el = self.try_find(obj.strategy, obj.locator)
            if el:
                self.repo.record_event(obj, "used")
                return el
            else:
                self.repo.record_event(obj, "failed")

        # 2) Heuristics based on metadata of best-known
        base_meta = {}
        if candidates:
            try:
                base_meta = json.loads(candidates[0].metadata_json or "{}")
            except Exception:
                base_meta = {}
        heur = self.generate_heuristics(base_meta)
        best_obj: UiObject | None = None
        chosen_el: WebElement | None = None
        best_conf = 0.0
        for strategy, locator, est_conf, meta in heur:
            el = self.try_find(strategy, locator)
            if el:
                # optional additional scoring (e.g., text similarity with meta)
                observed_text = (el.text or "").strip()
                wanted_text = (base_meta.get("text") or "").strip()
                sim = self._score_text_similarity(observed_text, wanted_text) if wanted_text else 0.0
                conf = max(est_conf, sim)
                # persist this candidate (as alternate)
                obj = self.repo.upsert_alternate(logical.app, logical.page, logical.name, strategy, locator, conf, meta)
                if conf > best_conf:
                    best_conf = conf
                    best_obj = obj
                    chosen_el = el
        if chosen_el and best_obj:
            # promote best
            others = [o for o in candidates if o.id != best_obj.id]
            self.repo.promote(best_obj, others, best_conf)
            self.repo.record_event(best_obj, "healed", notes=f"Auto-healed at {datetime.utcnow().isoformat()}", confidence=best_conf)
            return chosen_el

        # 3) give up
        raise NoSuchElementException(f"Unable to self-heal locator for {logical.app}/{logical.page}/{logical.name}")

# -----------------------
# SELF-HEALING DRIVER
# -----------------------
class SelfHealingDriver:
    def __init__(self, driver: WebDriver, repo: LocatorRepo):
        self.driver = driver
        self.repo = repo
        self.healer = Healer(driver, repo)

    def find(self, app: str, page: str, name: str) -> WebElement:
        logical = LogicalObject(app, page, name)
        candidates = self.repo.get_candidates(app, page, name)
        # try primary first
        for obj in candidates:
            if obj.is_primary:
                el = self.healer.try_find(obj.strategy, obj.locator)
                if el:
                    self.repo.record_event(obj, "used")
                    return el
                else:
                    self.repo.record_event(obj, "failed")
                    break  # proceed to healing
        # heal path
        return self.healer.heal(logical, candidates)

    # simple proxies
    def get(self, url: str):
        return self.driver.get(url)

    def quit(self):
        self.driver.quit()

# -----------------------
# DEMO / CLI
# -----------------------
SessionFactory = make_session_factory()
repo = LocatorRepo(SessionFactory)


def init_db():
    engine = create_engine(get_db_url(), future=True)
    Base.metadata.create_all(engine)
    print("DB initialized")


def seed_example():
    with SessionFactory() as s:
        # Seed a sample login button locator (primary) with metadata
        meta = {
            "tag": "button",
            "text": "Sign in",
            "id": "loginBtn",
            "classes": ["btn", "btn-primary"],
            "previous_xpath": "//form[@id='login']/button[@id='loginBtn']"
        }
        obj = UiObject(
            app="DemoApp", page="Login", name="LoginButton",
            strategy="id", locator="loginBtn", is_primary=True, priority=10,
            confidence=0.95, metadata_json=json.dumps(meta)
        )
        s.add(obj)
        s.commit()
        print("Seeded example locator for DemoApp/Login/LoginButton")


def run_demo():
    # NOTE: Edit for your browser/driver
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)

    sh = SelfHealingDriver(driver, repo)

    # Example flow
    sh.get("https://example.com/login")  # replace with real app
    try:
        login_btn = sh.find("DemoApp", "Login", "LoginButton")
        login_btn.click()
        print("Clicked login button (healing aware)")
    finally:
        sh.quit()


if __name__ == "__main__":
    if "--init-db" in sys.argv:
        init_db()
        sys.exit(0)
    if "--seed-example" in sys.argv:
        seed_example()
        sys.exit(0)
    if "--demo" in sys.argv:
        run_demo()
        sys.exit(0)
    print("Usage: python self_healing.py [--init-db | --seed-example | --demo]")

