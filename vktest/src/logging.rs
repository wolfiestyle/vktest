use anstyle::{AnsiColor, Reset};
use std::fmt::{self, Write};
use std::io::{IsTerminal, stderr};
use std::sync::Mutex;
use tracing::field::{Field, Visit};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::field::RecordFields;
use tracing_subscriber::fmt::format::{FormatFields, Writer};
use tracing_subscriber::fmt::time::{ChronoLocal, FormatTime};

const DEFAULT_FILTER: &str = if cfg!(debug_assertions) {
    "info,vkengine=debug,vkengine_egui=debug,gltf_import=debug,vktest=debug,native_scene=debug"
} else {
    "info"
};

pub fn init() {
    let stderr = stderr();
    let color = if stderr.is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty()) {
        anstream::AutoStream::choice(&stderr)
    } else {
        anstream::ColorChoice::Never
    };
    let directives = std::env::var(EnvFilter::DEFAULT_ENV).ok();
    let filter = EnvFilter::builder()
        .with_default_directive(tracing::level_filters::LevelFilter::INFO.into())
        .parse_lossy(directives.as_deref().filter(|value| !value.trim().is_empty()).unwrap_or(DEFAULT_FILTER));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(Mutex::new(anstream::AutoStream::new(stderr, color)))
        .with_ansi(color != anstream::ColorChoice::Never)
        .with_timer(GreyTime(ChronoLocal::new("%Y-%m-%d %H:%M:%S%.3f %:z".into())))
        .fmt_fields(CyanKeys)
        .init();
}

struct GreyTime(ChronoLocal);

impl FormatTime for GreyTime {
    fn format_time(&self, writer: &mut Writer<'_>) -> fmt::Result {
        if !writer.has_ansi_escapes() {
            return self.0.format_time(writer);
        }
        // The default event formatter dims the timer. Reset that before choosing grey.
        let grey = AnsiColor::BrightBlack.on_default();
        write!(writer, "{Reset}{grey}")?;
        let result = self.0.format_time(writer);
        write!(writer, "{}", grey.render_reset())?;
        result
    }
}

struct CyanKeys;

impl<'writer> FormatFields<'writer> for CyanKeys {
    fn format_fields<R: RecordFields>(&self, writer: Writer<'writer>, fields: R) -> fmt::Result {
        let mut visitor = FieldVisitor {
            writer,
            first: true,
            result: Ok(()),
        };
        fields.record(&mut visitor);
        visitor.result
    }
}

struct FieldVisitor<'a> {
    writer: Writer<'a>,
    first: bool,
    result: fmt::Result,
}

impl FieldVisitor<'_> {
    fn record_value(&mut self, name: &str, value: &dyn fmt::Debug) {
        if self.result.is_ok() && !name.starts_with("log.") {
            self.result = self.write_field(name, value);
        }
    }

    fn write_field(&mut self, name: &str, value: &dyn fmt::Debug) -> fmt::Result {
        if !self.first {
            self.writer.write_char(' ')?;
        }
        self.first = false;
        if name != "message" {
            let name = name.strip_prefix("r#").unwrap_or(name);
            if self.writer.has_ansi_escapes() {
                let cyan = AnsiColor::Cyan.on_default();
                write!(self.writer, "{cyan}{name}{}=", cyan.render_reset())?;
            } else {
                write!(self.writer, "{name}=")?;
            }
        }
        if self.writer.sanitizes_ansi_escapes() {
            write!(PlainText(&mut self.writer), "{value:?}")
        } else {
            write!(self.writer, "{value:?}")
        }
    }
}

impl Visit for FieldVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.record_value(field.name(), value);
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.record_debug(field, &format_args!("{value}"));
        } else {
            self.record_debug(field, &value);
        }
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        self.record_debug(field, &format_args!("{value}"));
        if let Some(source) = value.source() {
            self.record_value(&format!("{}.sources", field.name()), &ErrorSources(source));
        }
    }
}

struct ErrorSources<'a>(&'a (dyn std::error::Error + 'static));

impl fmt::Debug for ErrorSources<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = formatter.debug_list();
        let mut source = Some(self.0);
        while let Some(error) = source {
            list.entry(&format_args!("{error}"));
            source = error.source();
        }
        list.finish()
    }
}

// Keep terminal control sequences in logged text from overriding the formatter's styles.
struct PlainText<'a, 'writer>(&'a mut Writer<'writer>);

impl Write for PlainText<'_, '_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let mut start = 0;
        for (index, ch) in text.char_indices() {
            if matches!(ch, '\x07' | '\x08' | '\x0c' | '\x1b' | '\x7f'..='\u{9f}') {
                self.0.write_str(&text[start..index])?;
                write!(self.0, "{}", ch.escape_default())?;
                start = index + ch.len_utf8();
            }
        }
        self.0.write_str(&text[start..])
    }
}
